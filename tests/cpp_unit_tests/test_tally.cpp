#include "openmc/capi.h"
#include "openmc/settings.h"
#include "openmc/tallies/filter_energy.h"
#include "openmc/tallies/filter_legendre.h"
#include "openmc/tallies/filter_particle.h"
#include "openmc/tallies/filter_sph_harm.h"
#include "openmc/tallies/tally.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <fmt/core.h>
#include <pugixml.hpp>

#include <algorithm>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>

using namespace openmc;

TEST_CASE("Invalid tally nuclide names remain catchable")
{
  Tally* tally = Tally::create();
  REQUIRE_THROWS_WITH(tally->set_nuclides({"not-a-nuclide"}),
    "Could not add nuclide 'not-a-nuclide' to a tally: "
    "Nuclide 'not-a-nuclide' is not present in library.");
}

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

namespace {

// Collects what warning() writes to std::cerr while the object exists
class WarningLog {
public:
  WarningLog() : saved_ {std::cerr.rdbuf(buffer_.rdbuf())} {}
  ~WarningLog() { std::cerr.rdbuf(saved_); }

  // The text written, with each run of white space (including the line breaks
  // and indentation added by warning()) replaced by one space
  std::string text() const
  {
    std::istringstream words {buffer_.str()};
    std::string word;
    std::string result;
    while (words >> word)
      result += (result.empty() ? "" : " ") + word;
    return result;
  }

private:
  std::ostringstream buffer_;
  std::streambuf* saved_;
};

// Number of times that a text contains a string
int occurrences(const std::string& text, const std::string& part)
{
  int n = 0;
  for (auto pos = text.find(part); pos != std::string::npos;
       pos = text.find(part, pos + part.size()))
    ++n;
  return n;
}

enum class TransportMode { MULTIGROUP, NEUTRON, PHOTON };

const char* mode_name(TransportMode mode)
{
  switch (mode) {
  case TransportMode::MULTIGROUP:
    return "multigroup";
  case TransportMode::PHOTON:
    return "continuous energy with photon transport";
  default:
    return "continuous energy";
  }
}

// Sets the settings that the estimator rules read, and those that reading a
// tally with an IFP score from XML needs, and restores them all when it is
// destroyed
class EstimatorSettings {
public:
  explicit EstimatorSettings(TransportMode mode = TransportMode::NEUTRON)
    : run_CE_ {settings::run_CE},
      photon_transport_ {settings::photon_transport},
      run_mode_ {settings::run_mode}, n_inactive_ {settings::n_inactive},
      ifp_n_generation_ {settings::ifp_n_generation},
      ifp_lifetime_on_ {settings::ifp_lifetime_on},
      ifp_delayed_group_on_ {settings::ifp_delayed_group_on}
  {
    settings::run_mode = RunMode::EIGENVALUE;
    settings::n_inactive = 5;
    settings::ifp_n_generation = 2;
    set_mode(mode);
  }
  ~EstimatorSettings()
  {
    settings::run_CE = run_CE_;
    settings::photon_transport = photon_transport_;
    settings::run_mode = run_mode_;
    settings::n_inactive = n_inactive_;
    settings::ifp_n_generation = ifp_n_generation_;
    settings::ifp_lifetime_on = ifp_lifetime_on_;
    settings::ifp_delayed_group_on = ifp_delayed_group_on_;
  }

  void set_mode(TransportMode mode)
  {
    settings::run_CE = mode != TransportMode::MULTIGROUP;
    settings::photon_transport = mode == TransportMode::PHOTON;
  }

private:
  bool run_CE_;
  bool photon_transport_;
  RunMode run_mode_;
  int32_t n_inactive_;
  int ifp_n_generation_;
  bool ifp_lifetime_on_;
  bool ifp_delayed_group_on_;
};

// Removes the tallies that a test case creates when the case ends, which frees
// their IDs for the tallies of other test cases
class TallyRemover {
public:
  TallyRemover() : n_tallies_ {model::tallies.size()} {}
  ~TallyRemover()
  {
    while (model::tallies.size() > n_tallies_)
      openmc_remove_tally(model::tallies.size() - 1);
  }

private:
  size_t n_tallies_;
};

Filter* make_legendre_filter()
{
  auto* filter = dynamic_cast<LegendreFilter*>(Filter::create("legendre"));
  filter->set_order(1);
  return filter;
}

Filter* make_harmonics_filter(const std::string& cosine)
{
  auto* filter = dynamic_cast<SphericalHarmonicsFilter*>(
    Filter::create("sphericalharmonics"));
  filter->set_order(1);
  filter->set_cosine(cosine);
  return filter;
}

Filter* make_particle_filter(vector<ParticleType> particles)
{
  auto* filter = dynamic_cast<ParticleFilter*>(Filter::create("particle"));
  filter->set_particles(particles);
  return filter;
}

std::string describe(
  const vector<Filter*>& filters, const vector<std::string>& scores)
{
  std::string text = "filters:";
  for (const auto* f : filters) {
    text += " " + f->type_str();
    if (const auto* pf = dynamic_cast<const ParticleFilter*>(f)) {
      std::string particles;
      for (const auto& p : pf->particles())
        particles += (particles.empty() ? "" : " ") + p.str();
      text += "[" + particles + "]";
    }
  }
  text += ", scores:";
  for (const auto& s : scores)
    text += " " + s;
  return text;
}

// An ID that no tally has
int32_t unused_tally_id()
{
  int32_t id = 0;
  for (const auto& entry : model::tally_map)
    id = std::max(id, entry.first);
  return id + 1;
}

// The estimator of a tally with these filters and scores read from tallies.xml
TallyEstimator xml_estimator(
  const vector<Filter*>& filters, const vector<std::string>& scores)
{
  std::string ids;
  for (const auto* f : filters)
    ids += fmt::format(" {}", f->id());
  std::string score_list;
  for (const auto& s : scores)
    score_list += " " + s;
  std::string xml = fmt::format(
    "<tally id=\"{}\"><filters>{}</filters><scores>{}</scores></tally>",
    unused_tally_id(), ids, score_list);
  pugi::xml_document doc;
  REQUIRE(doc.load_string(xml.c_str()));

  // The constructor may warn about the particle filters, which is not checked
  // here, but it never writes the warning of check_estimator()
  WarningLog log;
  Tally tally(doc.child("tally"));
  CHECK(occurrences(log.text(), "track-length estimator") == 0);
  return tally.estimator_;
}

// A tally created at run time, as through openmc.lib, with its filters set
// before or after its scores
Tally* runtime_tally(vector<Filter*> filters, const vector<std::string>& scores,
  bool filters_first)
{
  Tally* tally = Tally::create();
  if (filters_first) {
    tally->set_filters(filters);
    tally->set_scores(scores);
  } else {
    tally->set_scores(scores);
    tally->set_filters(filters);
  }
  return tally;
}

void set_estimator(Tally* tally, const char* estimator)
{
  REQUIRE(openmc_tally_set_estimator(
            model::tally_map.at(tally->id()), estimator) == 0);
}

// Checks the estimator of a tally as simulation initialization does and
// returns the warnings written
std::string run_check(Tally* tally)
{
  WarningLog log;
  tally->check_estimator();
  return log.text();
}

// The warning written when the track-length estimator of a tally is replaced
std::string replacement_warning(
  int32_t id, TallyEstimator estimator, const std::string& decider)
{
  return fmt::format(
    "Tally {} cannot use a track-length estimator with its {}. {} estimator "
    "is used instead.",
    id, decider,
    estimator == TallyEstimator::ANALOG ? "An analog" : "A collision");
}

// Checks a tally as simulation initialization does. It then has the expected
// estimator, with one warning that names the filter or score that chose it if
// its estimator was replaced, and none if the decider is empty; checking it
// again changes nothing.
void expect_check(
  Tally* tally, TallyEstimator expected, const std::string& decider)
{
  auto text = run_check(tally);
  CHECK(tally->estimator_ == expected);
  if (decider.empty()) {
    CHECK(text.empty());
  } else {
    CHECK(occurrences(text, "WARNING:") == 1);
    CHECK(occurrences(
            text, replacement_warning(tally->id(), expected, decider)) == 1);
  }
  CHECK(run_check(tally).empty());
  CHECK(tally->estimator_ == expected);
}

} // namespace

TEST_CASE("Tally estimators chosen by filters do not depend on their order")
{
  TallyRemover remover;
  EstimatorSettings settings;
  auto* energyout = Filter::create("energyout");
  auto* legendre = make_legendre_filter();
  auto* production = Filter::create("particleproduction");
  auto* harmonics_scatter = make_harmonics_filter("scatter");
  auto* harmonics_particle = make_harmonics_filter("particle");
  auto* spatial = Filter::create("spatiallegendre");
  auto* zernike = Filter::create("zernike");
  auto* zernike_radial = Filter::create("zernikeradial");
  auto* reaction = Filter::create("reaction");
  auto* energy = Filter::create("energy");

  using TE = TallyEstimator;
  struct Case {
    vector<Filter*> filters;
    std::string score;
    TallyEstimator estimator;
    vector<Filter*> deciders; // the first of these in a tally is named
  };
  vector<Case> cases {
    // A filter that requires an analog estimator and one that cannot be used
    // with a track-length estimator
    {{legendre, spatial}, "flux", TE::ANALOG, {legendre}},
    {{energyout, spatial}, "kappa-fission", TE::ANALOG, {energyout}},
    {{harmonics_scatter, zernike}, "scatter", TE::ANALOG, {harmonics_scatter}},
    {{production, spatial}, "events", TE::ANALOG, {production}},
    {{legendre, zernike_radial}, "flux", TE::ANALOG, {legendre}},
    {{energyout, reaction}, "events", TE::ANALOG, {energyout}},
    {{production, zernike_radial, reaction}, "events", TE::ANALOG,
      {production}},
    {{harmonics_scatter, spatial, energy}, "flux", TE::ANALOG,
      {harmonics_scatter}},
    {{energyout, legendre, spatial}, "kappa-fission", TE::ANALOG,
      {energyout, legendre}},
    // Only filters that cannot be used with a track-length estimator
    {{spatial, zernike, reaction}, "flux", TE::COLLISION,
      {spatial, zernike, reaction}},
    {{harmonics_particle, zernike_radial}, "flux", TE::COLLISION,
      {zernike_radial}},
    // Neither
    {{harmonics_particle, energy}, "flux", TE::TRACKLENGTH, {}},
  };

  for (const auto& c : cases) {
    vector<size_t> order(c.filters.size());
    std::iota(order.begin(), order.end(), 0);
    do {
      vector<Filter*> filters;
      for (auto i : order)
        filters.push_back(c.filters[i]);
      INFO(describe(filters, {c.score}));
      CHECK(xml_estimator(filters, {c.score}) == c.estimator);

      // A tally created at run time gets the same estimator, and the warning
      // names the first filter that chose it
      std::string decider;
      for (const auto* f : filters) {
        if (std::find(c.deciders.begin(), c.deciders.end(), f) !=
            c.deciders.end()) {
          decider = f->type_str() + " filter";
          break;
        }
      }
      expect_check(runtime_tally(filters, {c.score}, false), c.estimator,
        c.estimator == TE::TRACKLENGTH ? "" : decider);
    } while (std::next_permutation(order.begin(), order.end()));
  }
}

TEST_CASE("Run-time tallies get the estimator of tallies.xml from filters")
{
  TallyRemover remover;
  EstimatorSettings settings;
  auto* energy = Filter::create("energy");
  auto* energyout = Filter::create("energyout");
  auto* legendre = make_legendre_filter();
  auto* harmonics_scatter = make_harmonics_filter("scatter");
  auto* harmonics_particle = make_harmonics_filter("particle");
  auto* production = Filter::create("particleproduction");
  auto* spatial = Filter::create("spatiallegendre");
  auto* zernike = Filter::create("zernike");
  auto* zernike_radial = Filter::create("zernikeradial");

  using TE = TallyEstimator;
  struct Case {
    vector<Filter*> filters;
    std::string score;
    TallyEstimator estimator;     // of the same tally read from tallies.xml
    TallyEstimator filters_first; // chosen by set_scores() after the filters
    std::string decider;          // named by the warning
  };
  vector<Case> cases {
    {{energy}, "flux", TE::TRACKLENGTH, TE::TRACKLENGTH, ""},
    {{energyout}, "nu-fission", TE::ANALOG, TE::ANALOG, "energyout filter"},
    {{energyout}, "scatter", TE::ANALOG, TE::ANALOG, "energyout filter"},
    {{energyout}, "kappa-fission", TE::ANALOG, TE::TRACKLENGTH,
      "energyout filter"},
    {{legendre}, "flux", TE::ANALOG, TE::TRACKLENGTH, "legendre filter"},
    {{legendre}, "scatter", TE::ANALOG, TE::ANALOG, "legendre filter"},
    {{harmonics_scatter}, "scatter", TE::ANALOG, TE::TRACKLENGTH,
      "sphericalharmonics filter"},
    {{harmonics_particle}, "flux", TE::TRACKLENGTH, TE::TRACKLENGTH, ""},
    {{production}, "events", TE::ANALOG, TE::TRACKLENGTH,
      "particleproduction filter"},
    {{spatial}, "flux", TE::COLLISION, TE::TRACKLENGTH,
      "spatiallegendre filter"},
    {{zernike}, "flux", TE::COLLISION, TE::TRACKLENGTH, "zernike filter"},
    {{zernike_radial}, "flux", TE::COLLISION, TE::TRACKLENGTH,
      "zernikeradial filter"},
    {{legendre, spatial}, "flux", TE::ANALOG, TE::TRACKLENGTH,
      "legendre filter"},
    {{spatial, legendre}, "flux", TE::ANALOG, TE::TRACKLENGTH,
      "legendre filter"},
    {{energyout, spatial}, "kappa-fission", TE::ANALOG, TE::TRACKLENGTH,
      "energyout filter"},
    {{spatial, energyout}, "kappa-fission", TE::ANALOG, TE::TRACKLENGTH,
      "energyout filter"},
    {{harmonics_scatter, zernike}, "scatter", TE::ANALOG, TE::TRACKLENGTH,
      "sphericalharmonics filter"},
    {{zernike, harmonics_scatter}, "scatter", TE::ANALOG, TE::TRACKLENGTH,
      "sphericalharmonics filter"},
    {{production, spatial}, "events", TE::ANALOG, TE::TRACKLENGTH,
      "particleproduction filter"},
    {{spatial, production}, "events", TE::ANALOG, TE::TRACKLENGTH,
      "particleproduction filter"},
    {{energyout, spatial}, "nu-fission", TE::ANALOG, TE::ANALOG,
      "energyout filter"},
    {{energy, energyout}, "nu-fission", TE::ANALOG, TE::ANALOG,
      "energyout filter"},
  };

  for (const auto& c : cases) {
    INFO(describe(c.filters, {c.score}));
    CHECK(xml_estimator(c.filters, {c.score}) == c.estimator);

    // Filters set before the scores: an estimator that set_scores() chose is
    // kept, and a track-length one is replaced
    {
      INFO("filters, scores");
      Tally* tally = runtime_tally(c.filters, {c.score}, true);
      CHECK(tally->estimator_ == c.filters_first);
      expect_check(tally, c.estimator,
        c.filters_first == TE::TRACKLENGTH ? c.decider : "");
    }

    // Scores set before the filters, so that only check_estimator() sees them
    {
      INFO("scores, filters");
      Tally* tally = runtime_tally(c.filters, {c.score}, false);
      CHECK(tally->estimator_ == TE::TRACKLENGTH);
      expect_check(tally, c.estimator, c.decider);
    }
  }
}

TEST_CASE("Run-time tallies keep estimators other than track length")
{
  TallyRemover remover;
  EstimatorSettings settings;
  auto* energy = Filter::create("energy");
  auto* energyout = Filter::create("energyout");
  auto* spatial = Filter::create("spatiallegendre");

  // A track-length estimator set explicitly is replaced like the default one
  Tally* tally = runtime_tally({energyout}, {"nu-fission"}, true);
  set_estimator(tally, "tracklength");
  expect_check(tally, TallyEstimator::ANALOG, "energyout filter");

  tally = runtime_tally({spatial}, {"flux"}, true);
  set_estimator(tally, "tracklength");
  expect_check(tally, TallyEstimator::COLLISION, "spatiallegendre filter");

  // Analog and collision estimators set at run time are kept, even where
  // tallies.xml gives another estimator
  tally = runtime_tally({energyout}, {"nu-fission"}, true);
  set_estimator(tally, "collision");
  expect_check(tally, TallyEstimator::COLLISION, "");

  tally = runtime_tally({spatial}, {"flux"}, true);
  set_estimator(tally, "analog");
  expect_check(tally, TallyEstimator::ANALOG, "");

  tally = runtime_tally({}, {"ifp-denominator"}, true);
  set_estimator(tally, "analog");
  expect_check(tally, TallyEstimator::ANALOG, "");

  tally = runtime_tally({}, {"nu-scatter"}, true);
  set_estimator(tally, "collision");
  expect_check(tally, TallyEstimator::COLLISION, "");

  // So is an analog estimator that set_scores() chose before the filters were
  // replaced
  tally = runtime_tally({energyout}, {"nu-fission"}, true);
  REQUIRE(tally->estimator_ == TallyEstimator::ANALOG);
  vector<Filter*> filters {energy};
  tally->set_filters(filters);
  expect_check(tally, TallyEstimator::ANALOG, "");
}

TEST_CASE("Run-time surface and pulse-height tallies keep their estimator")
{
  TallyRemover remover;
  EstimatorSettings settings;
  auto* surface = Filter::create("surface");
  auto* mesh_surface = Filter::create("meshsurface");
  auto* energyout = Filter::create("energyout");
  auto* spatial = Filter::create("spatiallegendre");

  // With filters that a volume tally cannot use with a track-length estimator
  Tally* tally = runtime_tally({surface, energyout}, {"current"}, true);
  REQUIRE(tally->type_ == TallyType::SURFACE);
  set_estimator(tally, "tracklength");
  expect_check(tally, TallyEstimator::TRACKLENGTH, "");

  tally = runtime_tally({mesh_surface, spatial}, {"current"}, true);
  REQUIRE(tally->type_ == TallyType::MESH_SURFACE);
  expect_check(tally, TallyEstimator::TRACKLENGTH, "");

  tally = runtime_tally({energyout}, {"pulse-height"}, false);
  REQUIRE(tally->type_ == TallyType::PULSE_HEIGHT);
  expect_check(tally, TallyEstimator::TRACKLENGTH, "");
}

TEST_CASE("The estimator check follows the constructor for every filter type")
{
  TallyRemover remover;
  EstimatorSettings settings;
  vector<Filter*> filters {Filter::create("energyout"), make_legendre_filter(),
    make_harmonics_filter("scatter"), make_harmonics_filter("particle"),
    Filter::create("spatiallegendre"), Filter::create("zernike"),
    Filter::create("zernikeradial"), Filter::create("particleproduction"),
    Filter::create("reaction"), make_particle_filter({ParticleType::neutron()}),
    Filter::create("energy")};

  // The estimator that each filter alone gives
  vector<TallyEstimator> alone;
  for (auto* f : filters)
    alone.push_back(xml_estimator({f}, {"events"}));
  CHECK(alone == vector<TallyEstimator> {TallyEstimator::ANALOG,
                   TallyEstimator::ANALOG, TallyEstimator::ANALOG,
                   TallyEstimator::TRACKLENGTH, TallyEstimator::COLLISION,
                   TallyEstimator::COLLISION, TallyEstimator::COLLISION,
                   TallyEstimator::ANALOG, TallyEstimator::COLLISION,
                   TallyEstimator::TRACKLENGTH, TallyEstimator::TRACKLENGTH});

  // Every filter alone and every ordered pair: a tally created at run time
  // gets the estimator of tallies.xml, and the warning names the first filter
  // that gives that estimator alone
  for (size_t i = 0; i < filters.size(); ++i) {
    for (size_t j = 0; j <= filters.size(); ++j) {
      if (j == i)
        continue;
      vector<size_t> members {i};
      if (j < filters.size())
        members.push_back(j);
      vector<Filter*> tally_filters;
      for (auto k : members)
        tally_filters.push_back(filters[k]);
      INFO(describe(tally_filters, {"events"}));
      auto estimator = xml_estimator(tally_filters, {"events"});
      std::string decider;
      for (auto k : members) {
        if (alone[k] == estimator && estimator != TallyEstimator::TRACKLENGTH) {
          decider = filters[k]->type_str() + " filter";
          break;
        }
      }
      CHECK((estimator == TallyEstimator::TRACKLENGTH) == decider.empty());
      expect_check(
        runtime_tally(tally_filters, {"events"}, false), estimator, decider);
    }
  }
}

namespace {

// The estimator that a score chooses in set_scores() for a volume tally with
// these filters, or a track-length one if it chooses none
TallyEstimator score_choice(
  const std::string& score, const vector<Filter*>& filters, TransportMode mode)
{
  bool energyout = false;
  bool legendre = false;
  bool neutrons_only = false;
  for (const auto* f : filters) {
    energyout = energyout || f->type() == FilterType::ENERGY_OUT;
    legendre = legendre || f->type() == FilterType::LEGENDRE;
    if (const auto* pf = dynamic_cast<const ParticleFilter*>(f)) {
      if (pf->particles() == vector<ParticleType> {ParticleType::neutron()})
        neutrons_only = true;
    }
  }
  using TE = TallyEstimator;
  if (score == "scatter")
    return legendre || energyout ? TE::ANALOG : TE::TRACKLENGTH;
  if (score == "nu-fission" || score == "delayed-nu-fission" ||
      score == "prompt-nu-fission")
    return energyout ? TE::ANALOG : TE::TRACKLENGTH;
  if (score == "nu-scatter")
    return mode != TransportMode::MULTIGROUP || energyout || legendre
             ? TE::ANALOG
             : TE::TRACKLENGTH;
  if (score == "heating")
    return mode == TransportMode::PHOTON && !neutrons_only ? TE::COLLISION
                                                           : TE::TRACKLENGTH;
  if (score == "ifp-time-numerator" || score == "ifp-beta-numerator" ||
      score == "ifp-denominator")
    return TE::COLLISION;
  return TE::TRACKLENGTH;
}

// The estimator that tallies.xml gives a tally and what the warning of
// check_estimator() names: the choices of the filters and then of each score,
// of which the last decides; the first choice of the final run of equal
// choices is named
std::pair<TallyEstimator, std::string> expected_choice(
  const vector<Filter*>& filters, const vector<std::string>& scores,
  TransportMode mode)
{
  using TE = TallyEstimator;
  vector<std::pair<TallyEstimator, std::string>> choices;
  const Filter* analog = nullptr;
  const Filter* collision = nullptr;
  for (const auto* f : filters) {
    switch (f->type()) {
    case FilterType::ENERGY_OUT:
    case FilterType::LEGENDRE:
    case FilterType::PARTICLE_PRODUCTION:
      analog = analog ? analog : f;
      break;
    case FilterType::SPHERICAL_HARMONICS:
      if (dynamic_cast<const SphericalHarmonicsFilter*>(f)->cosine() ==
          SphericalHarmonicsCosine::scatter)
        analog = analog ? analog : f;
      break;
    case FilterType::SPATIAL_LEGENDRE:
    case FilterType::ZERNIKE:
    case FilterType::ZERNIKE_RADIAL:
    case FilterType::REACTION:
      collision = collision ? collision : f;
      break;
    default:
      break;
    }
  }
  if (analog) {
    choices.emplace_back(TE::ANALOG, analog->type_str() + " filter");
  } else if (collision) {
    choices.emplace_back(TE::COLLISION, collision->type_str() + " filter");
  }
  for (const auto& s : scores) {
    auto choice = score_choice(s, filters, mode);
    if (choice != TE::TRACKLENGTH)
      choices.emplace_back(choice, s + " score");
  }
  if (choices.empty())
    return {TE::TRACKLENGTH, ""};
  auto first = choices.size() - 1;
  while (first > 0 && choices[first - 1].first == choices.back().first)
    --first;
  return {choices.back().first, choices[first].second};
}

// Whether tallies.xml refuses a tally with these filters and scores (with a
// fatal error, which would end this test)
bool refused(const vector<Filter*>& filters, const vector<std::string>& scores,
  TransportMode mode)
{
  bool energyout = false;
  for (const auto* f : filters)
    energyout = energyout || f->type() == FilterType::ENERGY_OUT;
  for (const auto& s : scores) {
    if (energyout && s == "flux")
      return true;
    if (mode == TransportMode::MULTIGROUP && s == "heating")
      return true;
  }
  return false;
}

} // namespace

TEST_CASE("Run-time tallies get the estimator of tallies.xml from scores")
{
  TallyRemover remover;
  EstimatorSettings settings;
  auto* energyout = Filter::create("energyout");
  auto* legendre = make_legendre_filter();
  auto* spatial = Filter::create("spatiallegendre");
  auto* neutron = make_particle_filter({ParticleType::neutron()});
  auto* photon = make_particle_filter({ParticleType::photon()});
  auto* neutron_photon =
    make_particle_filter({ParticleType::neutron(), ParticleType::photon()});
  auto* photon_neutron =
    make_particle_filter({ParticleType::photon(), ParticleType::neutron()});

  using TE = TallyEstimator;
  using TM = TransportMode;
  struct Case {
    TransportMode mode;
    vector<Filter*> filters;
    vector<std::string> scores;
    TallyEstimator estimator;     // of the same tally read from tallies.xml
    std::string decider;          // named when a track length is replaced
    TallyEstimator filters_first; // chosen by set_scores() after the filters
    TallyEstimator scores_first;  // chosen by set_scores() before them
  };
  vector<Case> cases {
    // nu-scatter chooses an analog estimator in continuous-energy mode, also
    // after a filter that chose a collision estimator
    {TM::NEUTRON, {}, {"nu-scatter"}, TE::ANALOG, "nu-scatter score",
      TE::ANALOG, TE::ANALOG},
    {TM::NEUTRON, {spatial}, {"nu-scatter"}, TE::ANALOG, "nu-scatter score",
      TE::ANALOG, TE::ANALOG},
    // A score that chooses the estimator that a filter chose is not named
    {TM::NEUTRON, {energyout}, {"nu-scatter"}, TE::ANALOG, "energyout filter",
      TE::ANALOG, TE::ANALOG},
    {TM::NEUTRON, {}, {"flux", "nu-scatter"}, TE::ANALOG, "nu-scatter score",
      TE::ANALOG, TE::ANALOG},
    // The IFP scores choose a collision estimator, also after a filter that
    // chose an analog one
    {TM::NEUTRON, {energyout}, {"ifp-time-numerator"}, TE::COLLISION,
      "ifp-time-numerator score", TE::COLLISION, TE::COLLISION},
    {TM::NEUTRON, {}, {"ifp-beta-numerator"}, TE::COLLISION,
      "ifp-beta-numerator score", TE::COLLISION, TE::COLLISION},
    // Of two scores that choose different estimators, the later one decides
    {TM::NEUTRON, {}, {"ifp-denominator", "nu-scatter"}, TE::ANALOG,
      "nu-scatter score", TE::ANALOG, TE::ANALOG},
    {TM::NEUTRON, {}, {"nu-scatter", "ifp-denominator"}, TE::COLLISION,
      "ifp-denominator score", TE::COLLISION, TE::COLLISION},
    // Without photon transport, heating chooses no estimator
    {TM::NEUTRON, {energyout}, {"heating"}, TE::ANALOG, "energyout filter",
      TE::TRACKLENGTH, TE::TRACKLENGTH},
    // scatter with an outgoing energy or a Legendre filter, and the nu-fission
    // scores with an outgoing energy filter, choose an analog estimator; set
    // before the filters, an IFP score already chose a collision estimator
    {TM::NEUTRON, {energyout}, {"ifp-denominator", "scatter"}, TE::ANALOG,
      "scatter score", TE::ANALOG, TE::COLLISION},
    {TM::NEUTRON, {legendre}, {"ifp-denominator", "scatter"}, TE::ANALOG,
      "scatter score", TE::ANALOG, TE::COLLISION},
    {TM::NEUTRON, {energyout}, {"ifp-denominator", "nu-fission"}, TE::ANALOG,
      "nu-fission score", TE::ANALOG, TE::COLLISION},
    {TM::NEUTRON, {energyout}, {"ifp-denominator", "delayed-nu-fission"},
      TE::ANALOG, "delayed-nu-fission score", TE::ANALOG, TE::COLLISION},
    {TM::NEUTRON, {energyout}, {"ifp-denominator", "prompt-nu-fission"},
      TE::ANALOG, "prompt-nu-fission score", TE::ANALOG, TE::COLLISION},
    // In multigroup mode, nu-scatter chooses an analog estimator only with an
    // outgoing energy or a Legendre filter
    {TM::MULTIGROUP, {}, {"nu-scatter"}, TE::TRACKLENGTH, "", TE::TRACKLENGTH,
      TE::TRACKLENGTH},
    {TM::MULTIGROUP, {legendre}, {"ifp-denominator", "nu-scatter"}, TE::ANALOG,
      "nu-scatter score", TE::ANALOG, TE::COLLISION},
    {TM::MULTIGROUP, {energyout}, {"ifp-denominator", "nu-scatter"}, TE::ANALOG,
      "nu-scatter score", TE::ANALOG, TE::COLLISION},
    // With photon transport, heating chooses a collision estimator unless a
    // particle filter restricts the tally to neutrons
    {TM::PHOTON, {}, {"heating"}, TE::COLLISION, "heating score", TE::COLLISION,
      TE::COLLISION},
    {TM::PHOTON, {energyout}, {"heating"}, TE::COLLISION, "heating score",
      TE::COLLISION, TE::COLLISION},
    {TM::PHOTON, {energyout, neutron}, {"heating"}, TE::ANALOG,
      "energyout filter", TE::TRACKLENGTH, TE::COLLISION},
    {TM::PHOTON, {energyout, neutron_photon}, {"heating"}, TE::COLLISION,
      "heating score", TE::COLLISION, TE::COLLISION},
    {TM::PHOTON, {energyout, photon}, {"heating"}, TE::COLLISION,
      "heating score", TE::COLLISION, TE::COLLISION},
    {TM::PHOTON, {photon_neutron}, {"heating"}, TE::COLLISION, "heating score",
      TE::COLLISION, TE::COLLISION},
    {TM::PHOTON, {neutron}, {"heating"}, TE::TRACKLENGTH, "", TE::TRACKLENGTH,
      TE::COLLISION},
    {TM::PHOTON, {photon, neutron}, {"heating"}, TE::TRACKLENGTH, "",
      TE::TRACKLENGTH, TE::COLLISION},
    {TM::PHOTON, {neutron, neutron_photon}, {"heating"}, TE::TRACKLENGTH, "",
      TE::TRACKLENGTH, TE::COLLISION},
    {TM::PHOTON, {energyout, photon, neutron}, {"heating"}, TE::ANALOG,
      "energyout filter", TE::TRACKLENGTH, TE::COLLISION},
    // No rule applies
    {TM::NEUTRON, {}, {"flux"}, TE::TRACKLENGTH, "", TE::TRACKLENGTH,
      TE::TRACKLENGTH},
  };

  for (const auto& c : cases) {
    settings.set_mode(c.mode);
    INFO(mode_name(c.mode) << ", " << describe(c.filters, c.scores));
    CHECK(xml_estimator(c.filters, c.scores) == c.estimator);

    // A track-length estimator set explicitly after both, in either order
    for (bool filters_first : {true, false}) {
      INFO((filters_first ? "filters" : "scores") << " first, track length");
      Tally* tally = runtime_tally(c.filters, c.scores, filters_first);
      set_estimator(tally, "tracklength");
      expect_check(tally, c.estimator, c.decider);
    }

    // The estimator that set_scores() chose is replaced only if it is a
    // track-length one. With the filters set first, that gives the estimator
    // of tallies.xml; with the scores set first, set_scores() did not see the
    // filters, and a collision estimator that it chose is kept.
    {
      INFO("filters, scores");
      Tally* tally = runtime_tally(c.filters, c.scores, true);
      CHECK(tally->estimator_ == c.filters_first);
      if (c.filters_first == TE::TRACKLENGTH) {
        expect_check(tally, c.estimator, c.decider);
      } else {
        CHECK(c.filters_first == c.estimator);
        expect_check(tally, c.filters_first, "");
      }
    }
    {
      INFO("scores, filters");
      Tally* tally = runtime_tally(c.filters, c.scores, false);
      CHECK(tally->estimator_ == c.scores_first);
      if (c.scores_first == TE::TRACKLENGTH) {
        expect_check(tally, c.estimator, c.decider);
      } else {
        expect_check(tally, c.scores_first, "");
      }
    }
  }

  // A filter replaced after the scores were set: heating with a neutron
  // particle filter chose no estimator, but with an outgoing energy filter
  // instead it needs a collision estimator
  settings.set_mode(TM::PHOTON);
  Tally* tally = runtime_tally({neutron}, {"heating"}, true);
  REQUIRE(tally->estimator_ == TE::TRACKLENGTH);
  vector<Filter*> filters {energyout};
  tally->set_filters(filters);
  CHECK(xml_estimator(filters, {"heating"}) == TE::COLLISION);
  expect_check(tally, TE::COLLISION, "heating score");
}

TEST_CASE("Run-time estimators follow tallies.xml for each filter and score")
{
  TallyRemover remover;
  EstimatorSettings settings;
  auto* energyout = Filter::create("energyout");
  auto* legendre = make_legendre_filter();
  auto* spatial = Filter::create("spatiallegendre");
  auto* neutron = make_particle_filter({ParticleType::neutron()});
  auto* photon = make_particle_filter({ParticleType::photon()});
  auto* neutron_photon =
    make_particle_filter({ParticleType::neutron(), ParticleType::photon()});

  vector<vector<Filter*>> filter_sets {{}, {energyout}, {legendre}, {spatial},
    {energyout, spatial}, {spatial, legendre}, {neutron}, {energyout, neutron},
    {energyout, neutron_photon}, {energyout, photon}, {photon, neutron}};
  vector<vector<std::string>> score_sets {{"flux"}, {"kappa-fission"},
    {"scatter"}, {"nu-fission"}, {"delayed-nu-fission"}, {"prompt-nu-fission"},
    {"nu-scatter"}, {"heating"}, {"ifp-time-numerator"}, {"ifp-beta-numerator"},
    {"ifp-denominator"}, {"ifp-denominator", "scatter"},
    {"ifp-denominator", "nu-fission"}, {"ifp-denominator", "nu-scatter"},
    {"nu-scatter", "ifp-denominator"}, {"heating", "scatter"},
    {"ifp-denominator", "delayed-nu-fission"},
    {"ifp-denominator", "prompt-nu-fission"}, {"nu-scatter", "heating"}};

  // Skipped, as tallies.xml refuses them: flux with an outgoing energy filter
  // and heating in multigroup mode
  int n_checked = 0;
  for (auto mode : {TransportMode::MULTIGROUP, TransportMode::NEUTRON,
         TransportMode::PHOTON}) {
    settings.set_mode(mode);
    for (const auto& filters : filter_sets) {
      for (const auto& scores : score_sets) {
        if (refused(filters, scores, mode))
          continue;
        ++n_checked;
        INFO(mode_name(mode) << ", " << describe(filters, scores));
        auto estimator = xml_estimator(filters, scores);
        auto expected = expected_choice(filters, scores, mode);
        CHECK(estimator == expected.first);

        for (bool filters_first : {true, false}) {
          INFO((filters_first ? "filters" : "scores") << " first");
          Tally* tally = runtime_tally(filters, scores, filters_first);
          set_estimator(tally, "tracklength");
          expect_check(tally, estimator, expected.second);
        }
      }
    }
  }
  CHECK(n_checked == 3 * 11 * 19 - 3 * 5 - 11 * 3);
}

TEST_CASE("Setting the filters of a tally resets its special filter indices")
{
  TallyRemover remover;
  auto* energy = Filter::create("energy");
  auto* energyout = Filter::create("energyout");
  auto* delayed_group = Filter::create("delayedgroup");

  Tally* tally = Tally::create();
  vector<Filter*> filters {energy, energyout};
  tally->set_filters(filters);
  CHECK(tally->energyout_filter_ == 1);
  filters = {energyout, energy};
  tally->set_filters(filters);
  CHECK(tally->energyout_filter_ == 0);
  CHECK(tally->delayedgroup_filter_ == C_NONE);

  // Without the outgoing energy filter, a flux score is accepted again
  filters = {energy};
  tally->set_filters(filters);
  REQUIRE(tally->energyout_filter_ == C_NONE);
  tally->set_scores({"flux"});
  CHECK(tally->scores_.size() == 1);

  filters = {energy, delayed_group};
  tally->set_filters(filters);
  CHECK(tally->delayedgroup_filter_ == 1);
  CHECK(tally->energyout_filter_ == C_NONE);

  // Without the delayed group filter, any score is accepted again
  filters = {energy};
  tally->set_filters(filters);
  REQUIRE(tally->delayedgroup_filter_ == C_NONE);
  tally->set_scores({"flux"});
  CHECK(tally->scores_.size() == 1);

  // Both at once, and no filters at all
  filters = {delayed_group, energyout};
  tally->set_filters(filters);
  CHECK(tally->delayedgroup_filter_ == 0);
  CHECK(tally->energyout_filter_ == 1);
  tally->set_filters({});
  CHECK(tally->delayedgroup_filter_ == C_NONE);
  CHECK(tally->energyout_filter_ == C_NONE);
}
