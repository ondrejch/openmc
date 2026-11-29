#include "openmc/particle.h"
#include "openmc/tallies/filter_delayedgroupborn.h"
#include "openmc/tallies/filter_energy.h"
#include "openmc/tallies/tally.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>

#include <stdexcept>
#include <string>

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

TEST_CASE("Delayed group born filter bins by the birth delayed group")
{
  auto* filter =
    dynamic_cast<DelayedGroupBornFilter*>(Filter::create("delayedgroupborn"));
  REQUIRE(filter);
  REQUIRE(filter->type_str() == "delayedgroupborn");
  REQUIRE(filter->type() == FilterType::DELAYED_GROUP_BORN);

  // A filter without groups matches nothing
  Particle p;
  FilterMatch empty;
  filter->get_all_bins(p, TallyEstimator::TRACKLENGTH, empty);
  REQUIRE(empty.bins_.empty());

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

  // The bin is given by the delayed group of the particle
  for (int bin = 0; bin < 3; ++bin) {
    p.delayed_group() = groups[bin];
    FilterMatch match;
    filter->get_all_bins(p, TallyEstimator::TRACKLENGTH, match);
    REQUIRE(match.bins_ == vector<int> {bin});
    REQUIRE(match.weights_ == vector<double> {1.0});
  }

  // A delayed group without a bin, or outside [0, MAX_DELAYED_GROUPS], is not
  // matched
  for (int g : {1, -1, MAX_DELAYED_GROUPS + 1}) {
    p.delayed_group() = g;
    FilterMatch no_match;
    filter->get_all_bins(p, TallyEstimator::ANALOG, no_match);
    REQUIRE(no_match.bins_.empty());
  }

  // The largest delayed group has a bin too. New groups replace the old ones,
  // and the weight of the particle is left to the scoring.
  vector<int> ends {MAX_DELAYED_GROUPS, 0};
  filter->set_groups(ends);
  REQUIRE(filter->n_bins() == 2);
  REQUIRE(filter->text_label(0) ==
          "Born from Delayed Group " + std::to_string(MAX_DELAYED_GROUPS));
  REQUIRE(filter->text_label(1) == "Born Prompt");
  p.wgt() = 0.5;
  for (int bin = 0; bin < 2; ++bin) {
    p.delayed_group() = ends[bin];
    FilterMatch match;
    filter->get_all_bins(p, TallyEstimator::COLLISION, match);
    REQUIRE(match.bins_ == vector<int> {bin});
    REQUIRE(match.weights_ == vector<double> {1.0});
  }
  p.delayed_group() = 2;
  FilterMatch old_group;
  filter->get_all_bins(p, TallyEstimator::COLLISION, old_group);
  REQUIRE(old_group.bins_.empty());

  // A tally does not treat the filter as a delayed group filter, so the score
  // restrictions of DelayedGroupFilter do not apply
  Tally* tally = Tally::create();
  tally->add_filter(filter);
  REQUIRE(tally->delayedgroup_filter_ == C_NONE);
  tally->set_scores({"nu-fission", "absorption"});
  REQUIRE(tally->scores_.size() == 2);
}
