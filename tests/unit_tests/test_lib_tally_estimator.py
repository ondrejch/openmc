"""Estimators of tallies created at run time through openmc.lib"""

import subprocess
import sys
import textwrap

import numpy as np
import openmc
import openmc.lib
import pytest

from tests.regression_tests import config


def _assert_equal_results(actual, desired):
    """Tally results scored from the same events, which may be added in
    another order when several threads score them"""
    assert actual.shape == desired.shape
    assert np.abs(actual - desired).max() <= 1e-10 * np.abs(desired).max()


@pytest.fixture
def two_group_model(run_in_tmpdir):
    # Fission neutrons are born in the fast group, but only thermal neutrons
    # cause fission
    groups = openmc.mgxs.EnergyGroups([0.0, 0.625, 2.0e7])
    xsdata = openmc.XSdata('medium', groups)
    xsdata.order = 0
    xsdata.set_total([1.0, 2.0])
    xsdata.set_absorption([0.1, 1.0])
    xsdata.set_scatter_matrix([[[0.5], [0.4]], [[0.0], [1.0]]])
    xsdata.set_fission([0.0, 0.5])
    xsdata.set_nu_fission([0.0, 1.0])
    xsdata.set_chi([1.0, 0.0])
    library = openmc.MGXSLibrary(groups)
    library.add_xsdata(xsdata)
    library.export_to_hdf5('two_group.h5')

    medium = openmc.Material()
    medium.set_density('macro', 1.0)
    medium.add_macroscopic('medium')

    model = openmc.Model()
    model.materials = openmc.Materials([medium])
    model.materials.cross_sections = 'two_group.h5'
    box = openmc.model.RectangularParallelepiped(
        -5.0, 5.0, -5.0, 5.0, -5.0, 5.0, boundary_type='reflective')
    model.geometry = openmc.Geometry([openmc.Cell(fill=medium, region=-box)])
    model.settings.energy_mode = 'multi-group'
    model.settings.run_mode = 'eigenvalue'
    model.settings.batches = 3
    model.settings.inactive = 1
    model.settings.particles = 2000
    model.settings.source = openmc.IndependentSource(
        space=openmc.stats.Point(),
        energy=openmc.stats.Discrete([1.0e6], [1.0]))

    # Tallies read from tallies.xml: nu-fission binned by the energy of the
    # neutrons emitted, and absorption with a Legendre and a spatial Legendre
    # filter in both orders
    energyout = openmc.EnergyoutFilter(groups.group_edges, filter_id=1)
    legendre = openmc.LegendreFilter(1, filter_id=2)
    spatial = openmc.SpatialLegendreFilter(1, 'x', -5.0, 5.0, filter_id=3)
    nu_fission = openmc.Tally(tally_id=1)
    nu_fission.filters = [energyout]
    nu_fission.scores = ['nu-fission']
    legendre_first = openmc.Tally(tally_id=2)
    legendre_first.filters = [legendre, spatial]
    legendre_first.scores = ['absorption']
    spatial_first = openmc.Tally(tally_id=3)
    spatial_first.filters = [spatial, legendre]
    spatial_first.scores = ['absorption']
    model.tallies = [nu_fission, legendre_first, spatial_first]
    return model


def test_estimators_set_at_simulation_init(two_group_model, mpi_intracomm,
                                           capfd):
    # No batch is run, so there are no results to print
    two_group_model.settings.verbosity = 1
    two_group_model.init_lib(output=False, event_based=config['event'],
                             intracomm=mpi_intracomm)
    try:
        energyout = openmc.lib.filters[1]
        legendre = openmc.lib.filters[2]
        spatial = openmc.lib.filters[3]

        # Run-time tallies with their filters set before their scores, and
        # after them, so that set_scores() does not see the filters
        expected = {}
        for filters, scores, estimator in [
            ([energyout], ['nu-fission'], 'analog'),
            ([energyout], ['kappa-fission'], 'analog'),
            ([legendre], ['flux'], 'analog'),
            ([spatial], ['flux'], 'collision'),
            ([legendre, spatial], ['absorption'], 'analog'),
            ([spatial, legendre], ['absorption'], 'analog'),
            ([], ['flux'], 'tracklength'),
        ]:
            for filters_first in (True, False):
                tally = openmc.lib.Tally()
                if filters_first:
                    tally.filters = filters
                    tally.scores = scores
                else:
                    tally.scores = scores
                    tally.filters = filters
                expected[tally.id] = estimator

        # An explicit track-length estimator is replaced as well, and analog
        # and collision estimators are kept
        for filters, scores, given, estimator in [
            ([spatial], ['flux'], 'tracklength', 'collision'),
            ([energyout], ['nu-fission'], 'collision', 'collision'),
            ([spatial], ['flux'], 'analog', 'analog'),
        ]:
            tally = openmc.lib.Tally()
            tally.filters = filters
            tally.scores = scores
            tally.estimator = given
            expected[tally.id] = estimator

        changed = {i for i, t in openmc.lib.tallies.items()
                   if t.estimator != expected.get(i, t.estimator)}
        capfd.readouterr()
        openmc.lib.simulation_init()
        err = capfd.readouterr().err

        # The tallies read from tallies.xml have analog estimators, whatever
        # the order of their filters
        for i in (1, 2, 3):
            assert openmc.lib.tallies[i].estimator == 'analog'
        for i, estimator in expected.items():
            assert openmc.lib.tallies[i].estimator == estimator, i

        # One warning for each tally whose estimator was replaced
        assert err.count('cannot use a track-length estimator') == len(changed)
        for i in changed:
            assert err.count(f'Tally {i} cannot use') == 1
        openmc.lib.simulation_finalize()
    finally:
        two_group_model.finalize_lib()


def test_run_time_twins_of_xml_tallies(two_group_model, mpi_intracomm):
    two_group_model.init_lib(output=False, event_based=config['event'],
                             intracomm=mpi_intracomm)
    try:
        energyout = openmc.lib.filters[1]
        legendre = openmc.lib.filters[2]
        spatial = openmc.lib.filters[3]

        # Run-time twins of the nu-fission tally, with the scores set before
        # the filters and after them
        scores_first = openmc.lib.Tally()
        scores_first.scores = ['nu-fission']
        scores_first.filters = [energyout]
        filters_first = openmc.lib.Tally()
        filters_first.filters = [energyout]
        filters_first.scores = ['nu-fission']

        # A run-time twin of the absorption tally with the Legendre filter
        # first
        absorption = openmc.lib.Tally()
        absorption.scores = ['absorption']
        absorption.filters = [legendre, spatial]

        openmc.lib.run(output=False)

        xml = openmc.lib.tallies[1]
        assert xml.num_realizations == 2
        nu_fission = xml.mean.ravel()
        assert nu_fission.shape == (2,)
        # Every neutron is emitted in the fast group (the second bin)
        assert nu_fission[0] == 0.0
        assert nu_fission[1] > 0.0
        for twin in (scores_first, filters_first):
            assert twin.num_realizations == xml.num_realizations
            _assert_equal_results(twin.mean.ravel(), nu_fission)

        # The same absorption is scored whatever the order of the filters
        legendre_first = openmc.lib.tallies[2].mean.reshape(2, 2)
        spatial_first = openmc.lib.tallies[3].mean.reshape(2, 2)
        assert np.abs(legendre_first).max() > 0.0
        _assert_equal_results(spatial_first.T, legendre_first)
        _assert_equal_results(absorption.mean.reshape(2, 2), legendre_first)
    finally:
        two_group_model.finalize_lib()


# Run-time filters replaced by filters of another type. Each case runs in its
# own process, since a fatal error ends the process.
_REPLACED_FILTERS = {
    'energyout': """
        tally = openmc.lib.Tally()
        tally.filters = [openmc.lib.EnergyoutFilter([0.0, 2.0e7])]
        tally.filters = [openmc.lib.EnergyFilter([0.0, 2.0e7])]
        tally.scores = ['flux']
    """,
    'delayedgroup': """
        tally = openmc.lib.Tally()
        tally.filters = [openmc.lib.DelayedGroupFilter([1])]
        tally.filters = [openmc.lib.EnergyFilter([0.0, 2.0e7])]
        tally.scores = ['flux']
    """,
    'energyout-run': """
        tally = openmc.lib.Tally()
        tally.filters = [openmc.lib.EnergyoutFilter([0.0, 0.625, 2.0e7])]
        tally.scores = ['nu-fission']
        tally.filters = [openmc.lib.EnergyFilter([0.0, 0.625, 2.0e7])]
        openmc.lib.run(output=False)
        assert tally.num_realizations == 2
    """,
}


@pytest.mark.parametrize('case', _REPLACED_FILTERS)
def test_replaced_special_filters(two_group_model, case):
    two_group_model.export_to_xml()
    args = ['--event'] if config['event'] else []
    script = textwrap.dedent(f"""
        import openmc.lib
        openmc.lib.init({args!r}, output=False)
    """) + textwrap.dedent(_REPLACED_FILTERS[case]) + textwrap.dedent("""
        openmc.lib.finalize()
        print('completed')
    """)
    result = subprocess.run([sys.executable, '-c', script],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[-1] == 'completed'
