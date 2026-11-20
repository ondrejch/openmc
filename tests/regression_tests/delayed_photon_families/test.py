import openmc
import pytest

from tests.testing_harness import PyAPITestHarness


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

    source = openmc.IndependentSource()
    source.space = openmc.stats.Point((0.0, 0.0, 0.0))
    source.energy = openmc.stats.Discrete([1.0e6], [1.0])

    model.settings.run_mode = 'fixed source'
    model.settings.particles = 1000
    model.settings.batches = 2
    model.settings.source = source
    model.settings.photon_transport = True
    model.settings.electron_treatment = 'led'
    model.settings.delayed_photon_scaling = False
    model.settings.cutoff = {'time_neutron': 1.0e-6}

    # Two families with lines above every prompt fission photon of U235
    model.settings.delayed_photon_families = [
        openmc.DelayedPhotonFamily(
            decay_constant=69.31471805599453, yield_=1.0,
            energy=openmc.stats.Discrete([1.0e7], [1.0]), nuclides=['U235']),
        openmc.DelayedPhotonFamily(
            decay_constant=0.6931471805599453, yield_=0.5,
            energy=openmc.stats.Discrete([1.1e7], [1.0])),
    ]

    windows = [9.999e6, 1.0001e7, 1.0999e7, 1.1001e7]
    times = [0.0, 1.0e-3, 1.0e-2, 1.0e-1, 1.0, 10.0, 1.0e300]

    # First-flight photons binned by their own emission time
    first_flight = openmc.Tally(name='first flight')
    first_flight.filters = [
        openmc.ParticleFilter(['photon']),
        openmc.CollisionFilter([0]),
        openmc.EnergyFilter(windows),
        openmc.TimeFilter(times),
    ]
    first_flight.scores = ['flux']

    # Delayed photons produced per energy window
    production = openmc.Tally(name='production')
    production.filters = [
        openmc.ParticleFilter(['neutron']),
        openmc.ParticleProductionFilter(['photon'], windows),
    ]
    production.scores = ['events']

    model.tallies = [first_flight, production]
    return model


def test_delayed_photon_families(model):
    harness = PyAPITestHarness('statepoint.2.h5', model)
    harness.main()
