import openmc
import pytest

from tests.testing_harness import PyAPITestHarness


@pytest.fixture
def model():
    """Fissile sphere with a neutron time cutoff that is often reached while
    fission neutrons of the same history are still banked. Event-based and
    history-based transport must give the same results."""
    model = openmc.Model()

    fuel = openmc.Material()
    fuel.add_nuclide('U235', 1.0)
    fuel.set_density('g/cm3', 18.75)
    model.materials = openmc.Materials([fuel])

    sphere = openmc.Sphere(r=4.0, boundary_type='vacuum')
    model.geometry = openmc.Geometry([openmc.Cell(fill=fuel, region=-sphere)])

    model.settings.run_mode = 'fixed source'
    model.settings.batches = 5
    model.settings.particles = 1000
    model.settings.cutoff = {'time_neutron': 2.0e-9}
    model.settings.source = openmc.IndependentSource(
        space=openmc.stats.Point(),
        energy=openmc.stats.Discrete([1.0e6], [1.0])
    )

    tally = openmc.Tally()
    tally.scores = ['flux', 'fission', 'events']
    model.tallies = [tally]

    return model


def test_time_cutoff_secondaries(model):
    harness = PyAPITestHarness('statepoint.5.h5', model)
    harness.main()
