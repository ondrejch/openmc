#include "openmc/delayed_photons.h"

#include <cmath> // for isfinite, log
#include <unordered_set>

#include <fmt/core.h>

#include "openmc/distribution_multi.h"
#include "openmc/error.h"
#include "openmc/hdf5_interface.h"
#include "openmc/material.h"
#include "openmc/nuclide.h"
#include "openmc/particle.h"
#include "openmc/random_lcg.h"
#include "openmc/settings.h"
#include "openmc/tallies/tally.h"
#include "openmc/xml_interface.h"

namespace openmc {

//==============================================================================
// Global variables
//==============================================================================

namespace data {

vector<DelayedPhotonFamily> delayed_photon_families;
vector<vector<int>> delayed_photon_index;
vector<vector<double>> delayed_photon_cdf;

} // namespace data

//==============================================================================
// DelayedPhotonFamily implementation
//==============================================================================

DelayedPhotonFamily::DelayedPhotonFamily(pugi::xml_node node)
{
  if (!check_for_node(node, "decay_constant")) {
    fatal_error("A delayed photon family must have a decay_constant.");
  }
  decay_constant_ = std::stod(get_node_value(node, "decay_constant"));
  if (!std::isfinite(decay_constant_) || decay_constant_ <= 0.0) {
    fatal_error(fmt::format("The decay constant of a delayed photon family "
                            "must be finite and positive, not {}.",
      decay_constant_));
  }

  if (!check_for_node(node, "yield")) {
    fatal_error("A delayed photon family must have a yield.");
  }
  yield_ = std::stod(get_node_value(node, "yield"));
  if (!std::isfinite(yield_) || yield_ <= 0.0) {
    fatal_error(fmt::format("The yield of a delayed photon family must be "
                            "finite and positive, not {}.",
      yield_));
  }

  if (check_for_node(node, "nuclides")) {
    nuclides_ = get_node_array<std::string>(node, "nuclides");
    if (nuclides_.empty()) {
      fatal_error("The nuclides attribute of a delayed photon family is "
                  "empty; omit it to attach the family to every fissionable "
                  "nuclide.");
    }
    std::unordered_set<std::string> seen;
    for (const auto& name : nuclides_) {
      if (!seen.insert(name).second) {
        fatal_error(fmt::format("Nuclide {} is listed more than once in a "
                                "delayed photon family.",
          name));
      }
    }
  }

  if (!check_for_node(node, "energy")) {
    fatal_error("A delayed photon family must have an energy distribution.");
  }
  energy_ = distribution_from_xml(node.child("energy"));
}

//==============================================================================
// Non-member functions
//==============================================================================

void read_delayed_photon_families(pugi::xml_node node)
{
  for (pugi::xml_node family : node.children("family")) {
    data::delayed_photon_families.emplace_back(family);
  }
  if (data::delayed_photon_families.empty())
    return;

  // Delayed photons are only meaningful when photons are transported and the
  // fission photon yield is not already scaled to account for them
  if (!settings::run_CE) {
    fatal_error("Delayed photon families are not supported in multigroup "
                "mode.");
  }
  if (!settings::photon_transport) {
    fatal_error(
      "Delayed photon families require photon transport to be turned on.");
  }
  if (settings::delayed_photon_scaling) {
    fatal_error("Delayed photon families require delayed_photon_scaling to "
                "be set to false; otherwise delayed photons would be counted "
                "twice.");
  }
  if (settings::use_decay_photons) {
    fatal_error("Delayed photon families cannot be combined with decay "
                "photons (use_decay_photons).");
  }
}

void finalize_delayed_photon_families()
{
  if (data::delayed_photon_families.empty())
    return;

  for (const auto& t : model::tallies) {
    if (t->type_ == TallyType::PULSE_HEIGHT) {
      fatal_error("Delayed photon families cannot be combined with "
                  "pulse-height tallies.");
    }
  }

  // Nuclides present in at least one material
  std::unordered_set<int> present;
  for (const auto& mat : model::materials) {
    for (int i_nuc : mat->nuclide_) {
      present.insert(i_nuc);
    }
  }

  data::delayed_photon_index.assign(data::nuclides.size(), {});
  data::delayed_photon_cdf.assign(data::nuclides.size(), {});

  for (int k = 0; k < data::delayed_photon_families.size(); ++k) {
    const auto& family = data::delayed_photon_families[k];
    vector<int> attached;
    if (family.nuclides_.empty()) {
      // Attach the family to every fissionable nuclide of the model
      for (int i = 0; i < data::nuclides.size(); ++i) {
        if (data::nuclides[i]->fissionable_ && present.count(i)) {
          attached.push_back(i);
        }
      }
    } else {
      for (const auto& name : family.nuclides_) {
        auto it = data::nuclide_map.find(name);
        if (it == data::nuclide_map.end() || !present.count(it->second)) {
          fatal_error(fmt::format("Nuclide {} of a delayed photon family is "
                                  "not present in any material.",
            name));
        }
        if (!data::nuclides[it->second]->fissionable_) {
          fatal_error(fmt::format("Nuclide {} of a delayed photon family is "
                                  "not fissionable.",
            name));
        }
        attached.push_back(it->second);
      }
    }

    for (int i : attached) {
      auto& cdf = data::delayed_photon_cdf[i];
      double previous = cdf.empty() ? 0.0 : cdf.back();
      data::delayed_photon_index[i].push_back(k);
      cdf.push_back(previous + family.yield_);
    }
  }
}

void sample_delayed_photons(Particle& p, int i_nuclide)
{
  // Find the families attached to the nuclide
  if (i_nuclide >= data::delayed_photon_index.size())
    return;
  const auto& index = data::delayed_photon_index[i_nuclide];
  if (index.empty())
    return;
  const auto& micro = p.neutron_xs(i_nuclide);
  if (micro.fission == 0.0)
    return;

  // Sample the number of delayed photons from the expected number per
  // collision, as for prompt photons
  const auto& cdf = data::delayed_photon_cdf[i_nuclide];
  double yield_total = cdf.back();
  double nu = yield_total * micro.fission / micro.total;
  int n = static_cast<int>(nu);
  if (prn(p.current_seed()) < nu - n)
    ++n;

  int i_photon = ParticleType::photon().transport_index();
  for (int j = 0; j < n; ++j) {
    // Sample the family by its share of the yield
    double cutoff = prn(p.current_seed()) * yield_total;
    int m = 0;
    while (m < cdf.size() - 1 && cdf[m] <= cutoff)
      ++m;
    const auto& family = data::delayed_photon_families[index[m]];

    // Sample the emission time; a photon emitted after the photon time cutoff
    // is neither created nor counted
    double delay = -std::log(prn(p.current_seed())) / family.decay_constant_;
    double t = p.time() + delay;
    if (t > settings::time_cutoff[i_photon])
      continue;

    // Sample the energy and an isotropic direction
    auto [E, wgt_E] = family.energy_->sample(p.current_seed());
    if (E >= data::energy_max[i_photon]) {
      fatal_error(fmt::format("Energy {} eV of a delayed photon is above the "
                              "photon data range.",
        E));
    }
    Direction u = isotropic_direction(p.current_seed());

    // Create the photon at the collision site with its emission time
    if (p.create_secondary(p.wgt() * wgt_E, u, E, ParticleType::photon())) {
      p.local_secondary_bank().back().time = t;
    }
  }
}

void write_delayed_photon_families(hid_t file_id)
{
  if (data::delayed_photon_families.empty())
    return;

  hid_t group = create_group(file_id, "delayed_photon_families");
  vector<double> decay_constants;
  vector<double> yields;
  vector<std::string> nuclides;
  for (int k = 0; k < data::delayed_photon_families.size(); ++k) {
    const auto& family = data::delayed_photon_families[k];
    decay_constants.push_back(family.decay_constant_);
    yields.push_back(family.yield_);

    // Nuclides the family is attached to, separated by spaces
    std::string names;
    for (int i = 0; i < data::delayed_photon_index.size(); ++i) {
      for (int k_attached : data::delayed_photon_index[i]) {
        if (k_attached == k) {
          if (!names.empty())
            names += " ";
          names += data::nuclides[i]->name_;
        }
      }
    }
    nuclides.push_back(names);
  }
  write_dataset(group, "decay_constant", decay_constants);
  write_dataset(group, "yield", yields);
  write_dataset(group, "nuclides", nuclides);
  close_group(group);
}

void free_memory_delayed_photons()
{
  data::delayed_photon_families.clear();
  data::delayed_photon_index.clear();
  data::delayed_photon_cdf.clear();
}

} // namespace openmc
