import math

import numpy as np
import openmc
import pytest

from tests.testing_harness import PyAPITestHarness

# Three families of U235 delayed photons with lines above every prompt
# fission photon, one window each, and a photon time cutoff of 1 s:
#   fast: decay constant 1e12/s, emitted within ~1e-12 s, all created
#   slow: decay constant 1e-12/s, emitted after ~1e12 s, none created
#   mid:  half-life 1 s, about half created
FAMILIES = [('fast', 1.0e12, 1.0e7), ('slow', 1.0e-12, 1.1e7),
            ('mid', math.log(2.0), 1.2e7)]
WINDOWS = [9.999e6, 1.0001e7, 1.0999e7, 1.1001e7, 1.1999e7, 1.2001e7]
TIME_CUTOFF = 1.0


@pytest.fixture
def model():
    model = openmc.Model()
    fuel = openmc.Material()
    fuel.set_density('g/cm3', 18.75)
    fuel.add_nuclide('U235', 1.0)
    model.materials.append(fuel)

    sphere = openmc.Sphere(r=4.0, boundary_type='vacuum')
    cell = openmc.Cell(fill=fuel, region=-sphere)
    model.geometry = openmc.Geometry([cell])

    # Eigenvalue mode with survival biasing, so that neutron weights differ
    # from one; without delayed neutrons the neutron clocks stay far below
    # the photon time cutoff
    settings = model.settings
    settings.run_mode = 'eigenvalue'
    settings.particles = 2000
    settings.batches = 12
    settings.inactive = 2
    settings.source = openmc.IndependentSource(space=openmc.stats.Point())
    settings.survival_biasing = True
    settings.create_delayed_neutrons = False
    settings.photon_transport = True
    settings.electron_treatment = 'led'
    settings.delayed_photon_scaling = False
    settings.cutoff = {'time_photon': TIME_CUTOFF}
    settings.delayed_photon_families = [
        openmc.DelayedPhotonFamily(
            decay_constant=lam, yield_=1.0,
            energy=openmc.stats.Discrete([energy], [1.0]), nuclides=['U235'])
        for _, lam, energy in FAMILIES
    ]

    production = openmc.Tally(name='production')
    production.filters = [
        openmc.ParticleFilter(['neutron']),
        openmc.ParticleProductionFilter(['photon'], WINDOWS),
    ]
    production.scores = ['events']

    fission = openmc.Tally(name='fission')
    fission.filters = [openmc.ParticleFilter(['neutron'])]
    fission.nuclides = ['U235']
    fission.scores = ['fission']
    fission.estimator = 'collision'

    first_flight = openmc.Tally(name='first flight')
    first_flight.filters = [
        openmc.ParticleFilter(['photon']),
        openmc.CollisionFilter([0]),
        openmc.EnergyFilter(WINDOWS),
        openmc.TimeFilter([0.0, TIME_CUTOFF, 1.0e300]),
    ]
    first_flight.scores = ['flux']

    model.tallies = [production, fission, first_flight]
    return model


class DelayedPhotonHarness(PyAPITestHarness):
    def _get_results(self):
        # The expected-value identities checked before the reference
        # comparison: the photons produced per window equal the yield times
        # the share created before the cutoff times the U235 fission rate,
        # with the neutron's weight and no keff factor
        with openmc.StatePoint(self._sp_name) as sp:
            production = sp.get_tally(name='production').sum.ravel()
            fission = sp.get_tally(name='fission').sum.ravel()[0]
            first_flight = sp.get_tally(name='first flight').sum
        windows = {name: production[2*k] for k, (name, _, _) in
                   enumerate(FAMILIES)}
        between = production[1::2]

        assert fission > 0.0
        assert np.all(between == 0.0)
        assert windows['slow'] == 0.0
        assert abs(windows['fast']/fission - 1.0) <= 0.05
        assert abs(windows['mid']/fission - 0.5) <= 0.05

        # No first-flight photon is scored after the cutoff
        first_flight = first_flight.reshape(len(WINDOWS) - 1, 2)
        assert np.all(first_flight[:, 1] == 0.0)
        assert first_flight[0, 0] > 0.0
        assert first_flight[2, 0] == 0.0
        return super()._get_results()


def test_delayed_photon_cutoff_weight(model):
    harness = DelayedPhotonHarness('statepoint.12.h5', model)
    harness.main()
