#include "openmc/capi.h"
#include "openmc/constants.h"
#include "openmc/particle.h"
#include "openmc/settings.h"
#include "openmc/tallies/filter_delayedgroupborn.h"
#include "openmc/tallies/filter_energy.h"
#include "openmc/tallies/filter_legendre.h"
#include "openmc/tallies/filter_lifetime_moment.h"
#include "openmc/tallies/tally.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <fmt/core.h>
#include <pugixml.hpp>

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>

#ifndef OPENMC_MPI
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace openmc;

TEST_CASE("Test add/set_filter")
{
  // create a new tally object
  Tally* tally = Tally::create();

  // create a new particle filter
  Filter* particle_filter = Filter::create("particle");

  // add the particle filter to the tally
  tally->add_filter(particle_filter);

  // the filter should be added to the tally
  REQUIRE(tally->filters().size() == 1);
  REQUIRE(model::filter_map[particle_filter->id()] == tally->filters(0));

  // add the particle filter to the tally again
  tally->add_filter(particle_filter);
  // the tally should have the same number of filters
  REQUIRE(tally->filters().size() == 1);

  // create a cell filter
  Filter* cell_filter = Filter::create("cell");
  tally->add_filter(cell_filter);

  // now the size of the filters should have increased
  REQUIRE(tally->filters().size() == 2);
  REQUIRE(model::filter_map[cell_filter->id()] == tally->filters(1));

  // if we set the filters explicitly there shouldn't be extra filters hanging
  // around
  tally->set_filters({&cell_filter, 1});

  REQUIRE(tally->filters().size() == 1);
  REQUIRE(model::filter_map[cell_filter->id()] == tally->filters(0));

  // set filters again using both filters
  std::vector<Filter*> filters = {cell_filter, particle_filter};
  tally->set_filters(filters);

  REQUIRE(tally->filters().size() == 2);
  REQUIRE(model::filter_map[cell_filter->id()] == tally->filters(0));
  REQUIRE(model::filter_map[particle_filter->id()] == tally->filters(1));

  // set filters with a duplicate filter, should only add the filter to the
  // tally once
  filters = {cell_filter, cell_filter};
  tally->set_filters(filters);
  REQUIRE(tally->filters().size() == 1);
  REQUIRE(model::filter_map[cell_filter->id()] == tally->filters(0));
}

// Regression test for 64-bit tally filter-bin counts (mesh x groups > 2^31).
TEST_CASE("Tally filter-bin count does not overflow 32 bits")
{
  // Two energy filters whose bin counts multiply to 2.5e9, above INT32_MAX.
  constexpr int64_t bins_per_filter = 50000;

  // Only the bin count matters here, so the edge values are an arbitrary ramp.
  std::vector<double> edges(bins_per_filter + 1);
  for (int64_t i = 0; i < bins_per_filter + 1; ++i)
    edges[i] = static_cast<double>(i);

  Tally* tally = Tally::create();
  for (int i = 0; i < 2; ++i) {
    Filter* filter = Filter::create("energy");
    dynamic_cast<EnergyFilter*>(filter)->set_bins(edges);
    tally->add_filter(filter);
  }
  tally->set_strides();

  // set_strides() previously accumulated this product in a 32-bit int.
  REQUIRE(tally->n_filter_bins() == bins_per_filter * bins_per_filter);
  REQUIRE(tally->n_filter_bins() > 2147483647);
}

TEST_CASE("Lifetime moment filter weights are powers of the lifetime")
{
  auto* filter =
    dynamic_cast<LifetimeMomentFilter*>(Filter::create("lifetimemoment"));
  REQUIRE(filter);
  REQUIRE(filter->type_str() == "lifetimemoment");

  // A new filter holds only the zeroth moment
  REQUIRE(filter->order() == 0);
  REQUIRE(filter->n_bins() == 1);

  filter->set_order(3);
  REQUIRE(filter->order() == 3);
  REQUIRE(filter->n_bins() == 4);

  // A negative order is rejected and leaves the filter unchanged
  REQUIRE_THROWS_AS(filter->set_order(-1), std::invalid_argument);
  REQUIRE(filter->n_bins() == 4);

  // Bin n carries the weight tau^n, with tau the time since birth
  Particle p;
  const double tau = 3.0e-5;
  p.lifetime() = tau;
  FilterMatch match;
  filter->get_all_bins(p, TallyEstimator::COLLISION, match);
  REQUIRE(match.bins_ == vector<int> {0, 1, 2, 3});
  REQUIRE(
    match.weights_ == vector<double> {1.0, tau, tau * tau, tau * tau * tau});

  // At birth only the zeroth moment is nonzero
  p.lifetime() = 0.0;
  FilterMatch match_birth;
  filter->get_all_bins(p, TallyEstimator::ANALOG, match_birth);
  REQUIRE(match_birth.weights_ == vector<double> {1.0, 0.0, 0.0, 0.0});
}

TEST_CASE("Lifetime moment filter avoids the track-length estimator")
{
  auto* lifetime_filter = Filter::create("lifetimemoment");
  auto* legendre_filter =
    dynamic_cast<LegendreFilter*>(Filter::create("legendre"));
  legendre_filter->set_order(1);

  // Build a tally from XML with the given filters and estimator element
  auto tally_estimator = [](int32_t id, const std::string& filters,
                           const std::string& estimator) {
    std::string xml = fmt::format(
      "<tally id=\"{}\"><filters>{}</filters><scores>total</scores>{}</tally>",
      id, filters, estimator);
    pugi::xml_document doc;
    REQUIRE(doc.load_string(xml.c_str()));
    Tally tally(doc.child("tally"));
    return tally.estimator_;
  };
  auto lifetime_id = std::to_string(lifetime_filter->id());
  auto both_ids = fmt::format("{} {}", legendre_filter->id(), lifetime_id);

  // The default track-length estimator is replaced by a collision estimator
  REQUIRE(tally_estimator(101, lifetime_id, "") == TallyEstimator::COLLISION);

  // Explicit analog and collision estimators are honored
  REQUIRE(tally_estimator(102, lifetime_id, "<estimator>analog</estimator>") ==
          TallyEstimator::ANALOG);
  REQUIRE(tally_estimator(103, lifetime_id,
            "<estimator>collision</estimator>") == TallyEstimator::COLLISION);

  // An explicit track-length estimator is an error
  REQUIRE_THROWS_AS(
    tally_estimator(104, lifetime_id, "<estimator>tracklength</estimator>"),
    std::runtime_error);

  // An analog estimator required by another filter is kept
  REQUIRE(tally_estimator(105, both_ids, "") == TallyEstimator::ANALOG);
}

TEST_CASE("Run-time tallies with a lifetime moment filter avoid track length")
{
  auto* lifetime_filter = Filter::create("lifetimemoment");
  auto* energy_filter = Filter::create("energy");

  // A tally created at run time keeps its estimator until it is checked
  Tally* tally = Tally::create();
  tally->add_filter(lifetime_filter);
  REQUIRE(tally->estimator_ == TallyEstimator::TRACKLENGTH);
  tally->check_estimator();
  REQUIRE(tally->estimator_ == TallyEstimator::COLLISION);

  // An analog estimator is kept
  Tally* analog = Tally::create();
  analog->add_filter(lifetime_filter);
  analog->estimator_ = TallyEstimator::ANALOG;
  analog->check_estimator();
  REQUIRE(analog->estimator_ == TallyEstimator::ANALOG);

  // Other tallies are not changed
  Tally* other = Tally::create();
  other->add_filter(energy_filter);
  other->check_estimator();
  REQUIRE(other->estimator_ == TallyEstimator::TRACKLENGTH);
}

TEST_CASE("Delayed group born filter bins by the birth delayed group")
{
  auto* filter =
    dynamic_cast<DelayedGroupBornFilter*>(Filter::create("delayedgroupborn"));
  REQUIRE(filter);
  REQUIRE(filter->type_str() == "delayedgroupborn");
  REQUIRE(filter->type() == FilterType::DELAYED_GROUP_BORN);

  vector<int> groups {0, 2, 3};
  filter->set_groups(groups);
  REQUIRE(filter->n_bins() == 3);
  REQUIRE(filter->text_label(0) == "Born Prompt");
  REQUIRE(filter->text_label(2) == "Born from Delayed Group 3");

  // Groups outside [0, MAX_DELAYED_GROUPS] and repeated groups are rejected,
  // and the filter is left unchanged
  vector<int> negative {0, -1};
  vector<int> too_large {MAX_DELAYED_GROUPS + 1};
  vector<int> repeated {1, 2, 1};
  REQUIRE_THROWS_AS(filter->set_groups(negative), std::invalid_argument);
  REQUIRE_THROWS_AS(filter->set_groups(too_large), std::invalid_argument);
  REQUIRE_THROWS_AS(filter->set_groups(repeated), std::invalid_argument);
  REQUIRE(filter->groups() == groups);
  REQUIRE(filter->n_bins() == 3);

  // The bin is given by the birth delayed group member. from_source() sets it
  // and delayed_group() from the same site; they differ here only to show
  // which one the filter reads.
  Particle p;
  p.delayed_group_born() = 2;
  p.delayed_group() = 3;
  FilterMatch match;
  filter->get_all_bins(p, TallyEstimator::TRACKLENGTH, match);
  REQUIRE(match.bins_ == vector<int> {1});
  REQUIRE(match.weights_ == vector<double> {1.0});

  // A birth group without a bin is not matched
  p.delayed_group_born() = 1;
  FilterMatch no_match;
  filter->get_all_bins(p, TallyEstimator::ANALOG, no_match);
  REQUIRE(no_match.bins_.empty());

  // A tally does not treat the filter as a delayed group filter, so any score
  // can be used with it
  Tally* tally = Tally::create();
  tally->add_filter(filter);
  REQUIRE(tally->delayedgroup_filter_ == C_NONE);
  tally->set_scores({"nu-fission", "absorption"});
  REQUIRE(tally->scores_.size() == 2);
}

namespace {

// Restores the two birth inheritance settings at the end of a test case
class BirthSettings {
public:
  BirthSettings()
    : photon_ {settings::photon_birth_inheritance},
      secondary_ {settings::secondary_birth_inheritance}
  {}
  ~BirthSettings()
  {
    settings::photon_birth_inheritance = photon_;
    settings::secondary_birth_inheritance = secondary_;
  }

private:
  bool photon_;
  bool secondary_;
};

#ifndef OPENMC_MPI
// Writes a stream straight to a file descriptor. A reporter may redirect
// std::cerr (the JUnit reporter does), so the child process points std::cerr
// at the pipe itself.
class FdBuffer : public std::streambuf {
public:
  explicit FdBuffer(int fd) : fd_ {fd} {}

protected:
  int_type overflow(int_type c) override
  {
    if (traits_type::eq_int_type(c, traits_type::eof()))
      return traits_type::not_eof(c);
    char ch = traits_type::to_char_type(c);
    return ::write(fd_, &ch, 1) == 1 ? c : traits_type::eof();
  }

  std::streamsize xsputn(const char* s, std::streamsize n) override
  {
    std::streamsize done = 0;
    while (done < n) {
      ssize_t k = ::write(fd_, s + done, n - done);
      if (k <= 0)
        break;
      done += k;
    }
    return done;
  }

private:
  int fd_;
};

// Exit status of a child process that called std::exit(), as fatal_error()
// does. The child leaves at once from an exit handler, so that no static
// object of the test run is destroyed in it.
constexpr int EXITED = 97;

// Exit status of a child process whose setup did not hold
constexpr int PRECONDITION = 98;

void leave_child()
{
  std::_Exit(EXITED);
}

// How a child process ended and what it wrote to std::cerr
struct ChildResult {
  int status;
  std::string err;
};

// Run body in a child process with photon birth inheritance on, from a model
// with no tally and no pulse-height cell. The child exits with status 0 if
// body returns and with EXITED if it calls std::exit(). Its fatal signals
// have their default action, so a child that crashes ends by its own signal
// and not in a handler of the test framework that it inherited.
ChildResult in_child(const std::function<void()>& body)
{
  int fds[2];
  REQUIRE(pipe(fds) == 0);
  std::cout.flush();
  std::cerr.flush();
  std::fflush(nullptr);
  pid_t pid = fork();
  REQUIRE(pid >= 0);
  if (pid == 0) {
    for (int sig : {SIGSEGV, SIGABRT, SIGFPE, SIGILL, SIGBUS})
      std::signal(sig, SIG_DFL);
    close(fds[0]);
    FdBuffer pipe_buffer {fds[1]};
    std::cerr.rdbuf(&pipe_buffer);
    std::atexit(leave_child);
    // Tallies made by other test cases of this run are not the child's
    model::tallies.clear();
    model::tally_map.clear();
    model::pulse_height_cells.clear();
    settings::photon_birth_inheritance = true;
    body();
    std::_Exit(0);
  }
  close(fds[1]);
  ChildResult result {0, ""};
  char buffer[256];
  ssize_t n;
  while ((n = read(fds[0], buffer, sizeof(buffer))) > 0)
    result.err.append(buffer, n);
  close(fds[0]);
  REQUIRE(waitpid(pid, &result.status, 0) == pid);
  return result;
}

// Restores the default action of a signal and raises it again
void raise_by_default(int sig)
{
  std::signal(sig, SIG_DFL);
  std::raise(sig);
}

// Gives each of the signals the handler raise_by_default() and restores the
// earlier actions when restore() is called or when it ends
class SignalHandlers {
public:
  explicit SignalHandlers(const vector<int>& signals)
  {
    struct sigaction action {};
    action.sa_handler = raise_by_default;
    sigemptyset(&action.sa_mask);
    for (int sig : signals) {
      struct sigaction old;
      if (sigaction(sig, &action, &old) != 0)
        return;
      signals_.push_back(sig);
      old_.push_back(old);
    }
    installed_ = true;
  }
  SignalHandlers(const SignalHandlers&) = delete;
  SignalHandlers& operator=(const SignalHandlers&) = delete;
  ~SignalHandlers() { restore(); }

  // Whether every signal was given the handler
  bool installed() const { return installed_; }

  // Restores the earlier actions and returns whether every one was restored
  bool restore()
  {
    bool restored = true;
    for (size_t i = 0; i < signals_.size(); ++i)
      restored = sigaction(signals_[i], &old_[i], nullptr) == 0 && restored;
    signals_.clear();
    old_.clear();
    return restored;
  }

private:
  vector<int> signals_;
  vector<struct sigaction> old_;
  bool installed_ {false};
};

// The handlers of the signals in this process
vector<void (*)(int)> handlers_of(const vector<int>& signals)
{
  vector<void (*)(int)> handlers;
  for (int sig : signals) {
    struct sigaction action;
    REQUIRE(sigaction(sig, nullptr, &action) == 0);
    handlers.push_back(action.sa_handler);
  }
  return handlers;
}
#endif

// The words of a message, one space apart (fatal_error() wraps long lines)
std::string words(const std::string& text)
{
  std::istringstream in {text};
  std::string word, out;
  while (in >> word)
    out += (out.empty() ? "" : " ") + word;
  return out;
}

} // namespace

TEST_CASE("Pulse-height scores are accepted without photon birth inheritance")
{
  BirthSettings restore;
  settings::photon_birth_inheritance = false;
  settings::secondary_birth_inheritance = GENERATE(false, true);

  Tally* tally = Tally::create();
  vector<std::string> scores {"pulse-height"};
  tally->set_scores(scores);
  REQUIRE(tally->type_ == TallyType::PULSE_HEIGHT);
  REQUIRE(tally->scores_ == vector<int> {SCORE_PULSE_HEIGHT});
}

TEST_CASE("Pulse-height scores are refused with photon birth inheritance")
{
#ifdef OPENMC_MPI
  // fatal_error() calls MPI_Abort, which would end the whole test run
  SKIP("The refusal is tested in a child process without MPI only");
#else
  // fatal_error() ends the process, so the scores are set in a child process
  // whose error output is read here
  bool secondary = GENERATE(false, true);
  ChildResult child = in_child([secondary] {
    settings::secondary_birth_inheritance = secondary;
    Tally* tally = Tally::create();
    vector<std::string> scores {"pulse-height"};
    tally->set_scores(scores);
  });

  INFO("child standard error: " << child.err);
  if (WIFSIGNALED(child.status))
    UNSCOPED_INFO("child ended by signal " << WTERMSIG(child.status));
  REQUIRE(WIFEXITED(child.status));
  REQUIRE(WEXITSTATUS(child.status) == EXITED);
  REQUIRE(words(child.err).find(
            "ERROR: Photon birth inheritance cannot be combined with "
            "pulse-height tallies.") != std::string::npos);
#endif
}

TEST_CASE("Simulation init refuses pulse-height scoring with photon birth "
          "inheritance")
{
#ifdef OPENMC_MPI
  SKIP("The refusal is tested in a child process without MPI only");
#else
  // openmc_simulation_init() refuses before it reads any nuclear data, either
  // a tally whose type was set without a pulse-height score
  // (openmc_tally_set_type) or pulse-height cells left in the process
  std::string source =
    GENERATE(as<std::string> {}, "tally type", "pulse-height cells");
  ChildResult child = in_child([&source] {
    // A failed precondition ends the child with a status of its own
    if (source == "tally type") {
      Tally* tally = Tally::create();
      vector<std::string> scores {"flux"};
      tally->set_scores(scores);
      int32_t index = model::tallies.size() - 1;
      if (openmc_tally_set_type(index, "pulse-height") != 0 ||
          tally->type_ != TallyType::PULSE_HEIGHT ||
          !model::pulse_height_cells.empty())
        std::_Exit(PRECONDITION);
    } else {
      model::pulse_height_cells.push_back(0);
      if (!model::tallies.empty())
        std::_Exit(PRECONDITION);
    }
    openmc_simulation_init();
  });

  INFO(source << "; child standard error: " << child.err);
  if (WIFSIGNALED(child.status))
    UNSCOPED_INFO("child ended by signal " << WTERMSIG(child.status));
  REQUIRE(WIFEXITED(child.status));
  REQUIRE(WEXITSTATUS(child.status) == EXITED);
  REQUIRE(words(child.err).find(
            "ERROR: Photon birth inheritance cannot be combined with "
            "pulse-height tallies.") != std::string::npos);
#endif
}

TEST_CASE("Child processes of the refusal tests have default signal actions")
{
#ifdef OPENMC_MPI
  SKIP("The child processes are run without MPI only");
#else
  // The test framework handles some of these signals and not others, so
  // every one of them has a handler of the test's own in the parent
  vector<int> signals {SIGSEGV, SIGABRT, SIGFPE, SIGILL, SIGBUS};
  SignalHandlers handlers {signals};
  REQUIRE(handlers.installed());
  vector<void (*)(int)> before = handlers_of(signals);
  REQUIRE(std::count(before.begin(), before.end(), raise_by_default) ==
          signals.size());

  ChildResult child = in_child([&signals] {
    for (int sig : signals) {
      struct sigaction old;
      if (sigaction(sig, nullptr, &old) != 0 || old.sa_handler != SIG_DFL)
        std::_Exit(PRECONDITION);
    }
  });

  // The actions are reset in the child process only
  vector<void (*)(int)> after = handlers_of(signals);
  size_t unchanged = 0;
  for (size_t i = 0; i < signals.size(); ++i)
    unchanged += after[i] == before[i];
  REQUIRE(unchanged == signals.size());
  REQUIRE(handlers.restore());

  INFO("child standard error: " << child.err);
  if (WIFSIGNALED(child.status))
    UNSCOPED_INFO("child ended by signal " << WTERMSIG(child.status));
  REQUIRE(WIFEXITED(child.status));
  REQUIRE(WEXITSTATUS(child.status) == 0);
#endif
}
