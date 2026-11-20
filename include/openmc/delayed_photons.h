//! \file delayed_photons.h
//! \brief Delayed fission photons emitted with a sampled delay

#ifndef OPENMC_DELAYED_PHOTONS_H
#define OPENMC_DELAYED_PHOTONS_H

#include <string>

#include "hdf5.h"
#include "pugixml.hpp"

#include "openmc/distribution.h" // for UPtrDist
#include "openmc/vector.h"

namespace openmc {

// Forward declaration
class Particle;

//==============================================================================
//! A family of delayed fission photons. Each photon is emitted after a delay
//! that is exponentially distributed with the family's decay constant.
//==============================================================================

class DelayedPhotonFamily {
public:
  explicit DelayedPhotonFamily(pugi::xml_node node);

  double decay_constant_;        //!< Decay constant in [1/s]
  double yield_;                 //!< Photons per fission of a listed nuclide
  vector<std::string> nuclides_; //!< Listed nuclides (empty: all fissionable)
  UPtrDist energy_;              //!< Energy distribution of photons in [eV]
};

//==============================================================================
// Global variables
//==============================================================================

namespace data {

extern vector<DelayedPhotonFamily> delayed_photon_families;

//! Indices of the families attached to each nuclide
extern vector<vector<int>> delayed_photon_index;

//! Cumulative yields of the families attached to each nuclide
extern vector<vector<double>> delayed_photon_cdf;

} // namespace data

//==============================================================================
// Non-member functions
//==============================================================================

//! Read delayed photon families from the settings XML node
//! \param[in] node  <delayed_photon_families> element
void read_delayed_photon_families(pugi::xml_node node);

//! Attach delayed photon families to the nuclides of the model
void finalize_delayed_photon_families();

//! Create delayed fission photons at a neutron collision
//! \param[in] p          Neutron undergoing a collision
//! \param[in] i_nuclide  Index of the sampled nuclide
void sample_delayed_photons(Particle& p, int i_nuclide);

//! Write the delayed photon families to a state point
//! \param[in] file_id  HDF5 file handle
void write_delayed_photon_families(hid_t file_id);

//! Free memory associated with delayed photon families
void free_memory_delayed_photons();

} // namespace openmc

#endif // OPENMC_DELAYED_PHOTONS_H
