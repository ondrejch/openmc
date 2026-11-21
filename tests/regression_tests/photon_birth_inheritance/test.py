"""Exact checks of <photon_birth_inheritance>.

Every check holds for any random number sequence, so the tests run with
--event and --mpi as well.

The model is three nested cubes (cells c0, c1, c2) of water, iron and lead
with a 2 MeV neutron point source in c0. Below the thresholds of (n,2n) and
the other reactions that make neutrons, and without fission or neutron
weight windows, every neutron is a source neutron, born at the source.
Capture and inelastic photons are made in every cell. With the option on,
every photon, the photons that photons make (fluorescence, annihilation and
thick-target bremsstrahlung photons) and the split copies of photons
therefore carry the birth of the source: every photon tally by birth mesh
bin or birth cell is exactly zero outside the bin and cell of the source,
whatever <secondary_birth_inheritance> says. Photon weight windows
in every cell of a 10 x 10 x 10 mesh split each photon made at full weight
into ten, so most photons are split copies. The source point lies inside one
bin b0 of a 4 x 4 x 4 birth mesh that does not hold the origin, where a
birth position that is lost reads as (0, 0, 0).

"""
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import openmc
import pytest

from tests.regression_tests import config


# Half-widths of the cubes of cells c0, c1 and c2 [cm]
HALF_WIDTHS = (4.0, 8.0, 12.0)
SOURCE = (-3.1, 1.9, 1.3)
SOURCE_ENERGY = 2.0e6
WW_DIMENSION = (10, 10, 10)
BORN_DIMENSION = (4, 4, 4)
ESTIMATORS = ('tracklength', 'collision', 'analog')

# Relative tolerance of "equals" against the absolute maximum of the reference
RTOL = 1.0e-12

# Smallest share outside the bin and cell of the source that shows that
# photons are born elsewhere without the option
MIN_SHARE = 1.0e-3

# Largest mean photon weight at analog collisions that shows that most
# photons are split copies (unsplit photons have weight 1)
MAX_MEAN_WEIGHT = 0.5


# =============================================================================
# Model
# =============================================================================

def _mesh(dimension):
    mesh = openmc.RegularMesh()
    mesh.lower_left = (-HALF_WIDTHS[-1],) * 3
    mesh.upper_right = (HALF_WIDTHS[-1],) * 3
    mesh.dimension = dimension
    return mesh


def mesh_bin(dimension, point):
    """Return the filter bin of the mesh cell that contains a point (x varying
    fastest)"""
    width = 2.0 * HALF_WIDTHS[-1] / np.array(dimension)
    i, j, k = (int(x) for x in
               np.floor((np.array(point) + HALF_WIDTHS[-1]) / width))
    return i + dimension[0] * (j + dimension[1] * k)


def _geometry(fills):
    boxes = [openmc.model.RectangularParallelepiped(-h, h, -h, h, -h, h)
             for h in HALF_WIDTHS[:-1]]
    h = HALF_WIDTHS[-1]
    boxes.append(openmc.model.RectangularParallelepiped(
        -h, h, -h, h, -h, h, boundary_type='vacuum'))
    cells = [openmc.Cell(fill=fills[0], region=-boxes[0])]
    for i in (1, 2):
        cells.append(openmc.Cell(fill=fills[i],
                                 region=+boxes[i - 1] & -boxes[i]))
    return openmc.Geometry(cells), cells


def ce_model(photon_opt_in=None, secondary_opt_in=None, shared_bank=True,
             photon_transport=True, particles=1000, batches=2):
    water = openmc.Material(name='water')
    water.add_nuclide('H1', 2.0)
    water.add_nuclide('O16', 1.0)
    water.set_density('g/cm3', 1.0)
    iron = openmc.Material(name='Fe56')
    iron.add_nuclide('Fe56', 1.0)
    iron.set_density('g/cm3', 7.874)
    lead = openmc.Material(name='Pb208')
    lead.add_nuclide('Pb208', 1.0)
    lead.set_density('g/cm3', 11.34)
    fills = [water, iron, lead]
    model = openmc.Model()
    model.materials = openmc.Materials(fills)
    model.geometry, cells = _geometry(fills)

    settings = model.settings
    settings.run_mode = 'fixed source'
    settings.particles = particles
    settings.batches = batches
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Point(SOURCE),
        energy=openmc.stats.Discrete([SOURCE_ENERGY], [1.0]))
    settings.photon_transport = photon_transport
    if photon_transport:
        settings.electron_treatment = 'ttb'
        ww_mesh = _mesh(WW_DIMENSION)
        ones = np.ones(WW_DIMENSION + (1,))
        settings.weight_windows = [openmc.WeightWindows(
            ww_mesh, 0.05 * ones, 0.1 * ones, energy_bounds=[0.0, 2.0e7],
            particle_type='photon')]
    settings.shared_secondary_bank = shared_bank
    if photon_opt_in is not None:
        settings.photon_birth_inheritance = photon_opt_in
    if secondary_opt_in is not None:
        settings.secondary_birth_inheritance = secondary_opt_in
    return model, cells


def _tally(name, filters, scores, estimator):
    tally = openmc.Tally(name=name)
    tally.filters = filters
    tally.scores = scores
    tally.estimator = estimator
    return tally


def birth_tallies(cells):
    """Neutron and photon flux by birth mesh bin and birth cell, and without
    birth filter, for every estimator; photon weight and events at analog
    collisions; photons made by photons"""
    tallies = []
    for estimator in ESTIMATORS:
        particles = openmc.ParticleFilter(['neutron', 'photon'])
        tallies.append(_tally(f'all {estimator}', [particles], ['flux'],
                              estimator))
        tallies.append(_tally(
            f'mesh born {estimator}',
            [particles, openmc.MeshBornFilter(_mesh(BORN_DIMENSION))],
            ['flux'], estimator))
        tallies.append(_tally(
            f'cell born {estimator}',
            [particles, openmc.CellBornFilter(cells)], ['flux'], estimator))
    tallies.append(_tally('photon weight',
                          [openmc.ParticleFilter(['photon'])],
                          ['total', 'events'], 'analog'))
    tallies.append(_tally('photons from photons',
                          [openmc.ParticleFilter(['photon']),
                           openmc.ParticleProductionFilter(['photon'])],
                          ['events'], 'analog'))
    return tallies


def run_kwargs(directory):
    kwargs = {'cwd': directory, 'openmc_exec': config['exe'],
              'event_based': config['event']}
    if config['mpi']:
        kwargs['mpi_args'] = [config['mpiexec'], '-n', config['mpi_np']]
    return kwargs


# =============================================================================
# Results
# =============================================================================

def tally_sum(statepoint, name):
    """Sum over realizations, as (filter bins, scores)"""
    tally = statepoint.get_tally(name=name)
    return tally.sum.reshape(tally.num_filter_bins, len(tally.scores))


def by_particle(statepoint, name):
    """Flux sums of a tally by particle and birth bin, as (neutron, photon)"""
    sums = tally_sum(statepoint, name)[:, 0]
    return sums.reshape(2, -1)


def attributes(path):
    with h5py.File(path, 'r') as f:
        return {key: (int(f.attrs[key]) if key in f.attrs else None)
                for key in ('photon_birth_inheritance',
                            'secondary_birth_inheritance')}


def relative_difference(x, reference):
    return np.abs(x - reference).max() / np.abs(reference).max()


def birth_sources():
    """(tally kind, index of the bin of the source)"""
    return (('mesh born', mesh_bin(BORN_DIMENSION, SOURCE)), ('cell born', 0))


# =============================================================================
# Tests
# =============================================================================

def test_design():
    """The source lies inside cell c0 and inside its birth mesh bin, the bin
    does not hold the origin, and the source energy is below the thresholds
    of the reactions of H-1, O-16, Fe-56 and Pb-208 that make neutrons"""
    assert all(abs(x) < HALF_WIDTHS[0] - 0.5 for x in SOURCE)
    width = 2.0 * HALF_WIDTHS[-1] / np.array(BORN_DIMENSION)
    offset = (np.array(SOURCE) + HALF_WIDTHS[-1]) / width
    assert np.all(np.abs(offset - np.round(offset)) * width >= 0.2)
    assert mesh_bin(BORN_DIMENSION, SOURCE) != \
        mesh_bin(BORN_DIMENSION, (0.0, 0.0, 0.0))
    # Lowest thresholds of (n,2n), (n,np), (n,nd), (n,na): Pb-208 (n,2n) at
    # 7.4 MeV, Fe-56 (n,na) at 7.8 MeV, O-16 (n,2n) at 16.6 MeV; H-1 has
    # none
    assert SOURCE_ENERGY < 7.0e6


CASES = {
    # case: (photon_opt_in, secondary_opt_in, shared_bank)
    'on': (True, None, True),
    'off': (None, None, True),
    'on local bank': (True, None, False),
    'on with secondary': (True, True, True),
}


@pytest.fixture(scope='module')
def statepoints(tmp_path_factory):
    """Run each case once"""
    cache = {}

    def get(case):
        if case not in cache:
            directory = tmp_path_factory.mktemp(case.replace(' ', '_'))
            photon, secondary, shared = CASES[case]
            model, cells = ce_model(photon, secondary, shared)
            model.tallies = birth_tallies(cells)
            cache[case] = model.run(**run_kwargs(directory))
        return cache[case]
    return get


def assert_photons_born_at_source(path):
    with openmc.StatePoint(path) as sp:
        for estimator in ESTIMATORS:
            reference = tally_sum(sp, f'all {estimator}')[:, 0]
            assert reference[1] > 0.0, estimator
            for kind, index in birth_sources():
                key = f'{kind} {estimator}'
                for particle, sums in zip(('neutron', 'photon'),
                                          by_particle(sp, key)):
                    i = 0 if particle == 'neutron' else 1
                    outside = np.delete(sums, index)
                    assert np.all(outside == 0.0), (key, particle, outside)
                    assert relative_difference(
                        sums[index:index + 1], reference[i:i + 1]) <= RTOL, \
                        (key, particle)


@pytest.mark.parametrize('case', ['on', 'on local bank', 'on with secondary'])
def test_photons_inherit_source_birth(statepoints, case):
    """With the option, every neutron and photon event is in the birth bin and
    birth cell of the source, for every estimator"""
    path = statepoints(case)
    attrs = attributes(path)
    assert attrs['photon_birth_inheritance'] == 1
    assert attrs['secondary_birth_inheritance'] == \
        (1 if CASES[case][1] else 0)
    assert_photons_born_at_source(path)


@pytest.mark.parametrize('case', ['on', 'on local bank'])
def test_photons_are_split_and_make_photons(statepoints, case):
    """Most photon collisions are made by split copies, and photons make
    photons, so the birth of split copies and of photon cascades is
    checked"""
    with openmc.StatePoint(statepoints(case)) as sp:
        total, events = tally_sum(sp, 'photon weight')[0]
        made = tally_sum(sp, 'photons from photons')[0, 0]
    assert events > 0.0
    assert total / events <= MAX_MEAN_WEIGHT, total / events
    assert made > 0.0


def test_photons_born_elsewhere_without_option(statepoints):
    """Power: without the option, photons are born where they are made, while
    every neutron is still born at the source; the state point has no
    attribute"""
    path = statepoints('off')
    assert attributes(path) == {'photon_birth_inheritance': None,
                                'secondary_birth_inheritance': 0}
    with openmc.StatePoint(path) as sp:
        for estimator in ESTIMATORS:
            for kind, index in birth_sources():
                key = f'{kind} {estimator}'
                neutron, photon = by_particle(sp, key)
                assert np.all(np.delete(neutron, index) == 0.0), key
                share = np.delete(photon, index).sum() / photon.sum()
                assert share >= MIN_SHARE, (key, share)


def test_option_changes_no_transport(statepoints):
    """The option changes no random number and no transport: the tallies
    without birth filter, and the neutron tallies by birth, are the same with
    and without it"""
    with openmc.StatePoint(statepoints('on')) as on, \
            openmc.StatePoint(statepoints('off')) as off:
        for estimator in ESTIMATORS:
            name = f'all {estimator}'
            assert relative_difference(tally_sum(on, name),
                                       tally_sum(off, name)) <= RTOL, name
            for kind, _ in birth_sources():
                name = f'{kind} {estimator}'
                assert relative_difference(
                    by_particle(on, name)[0], by_particle(off, name)[0]) \
                    <= RTOL, name
        for name in ('photon weight', 'photons from photons'):
            assert relative_difference(tally_sum(on, name),
                                       tally_sum(off, name)) <= RTOL, name


# =============================================================================
# Refusals
# =============================================================================

def _write_with_option(model, directory, value):
    """Export a model and set the option in settings.xml by hand, since the
    Python API refuses to write it without photon transport"""
    model.export_to_xml(directory)
    path = directory / 'settings.xml'
    tree = ET.parse(path)
    ET.SubElement(tree.getroot(), 'photon_birth_inheritance').text = value
    tree.write(path)


def _mg_model(directory):
    groups = openmc.mgxs.EnergyGroups([0.0, 2.0e7])
    xsdata = openmc.XSdata('scatterer', groups)
    xsdata.order = 0
    xsdata.set_total([1.0])
    xsdata.set_absorption([0.5])
    xsdata.set_scatter_matrix([[[0.5]]])
    library = openmc.MGXSLibrary(groups)
    library.add_xsdata(xsdata)
    library.export_to_hdf5(directory / 'mgxs.h5')

    material = openmc.Material()
    material.set_density('macro', 1.0)
    material.add_macroscopic('scatterer')
    model = openmc.Model()
    model.materials = openmc.Materials([material])
    model.materials.cross_sections = str(directory / 'mgxs.h5')
    model.geometry = openmc.Geometry([openmc.Cell(
        fill=material,
        region=-openmc.Sphere(r=4.0, boundary_type='vacuum'))])
    model.settings.energy_mode = 'multi-group'
    model.settings.run_mode = 'fixed source'
    model.settings.particles = 100
    model.settings.batches = 1
    return model


@pytest.mark.parametrize('mode', ['continuous-energy', 'multi-group'])
def test_refused_without_photon_transport(tmp_path, mode):
    if mode == 'multi-group':
        model = _mg_model(tmp_path)
    else:
        model, _ = ce_model(photon_transport=False, particles=100, batches=1)
    _write_with_option(model, tmp_path, 'true')
    with pytest.raises(RuntimeError, match='requires photon transport'):
        openmc.run(output=False, **run_kwargs(tmp_path))


@pytest.mark.parametrize('mode', ['continuous-energy', 'multi-group'])
def test_off_without_photon_transport_runs(tmp_path, mode):
    """The option set false is accepted without photon transport, and the
    state point has no attribute"""
    if mode == 'multi-group':
        model = _mg_model(tmp_path)
    else:
        model, _ = ce_model(photon_transport=False, particles=100, batches=1)
    _write_with_option(model, tmp_path, 'false')
    openmc.run(output=False, **run_kwargs(tmp_path))
    attrs = attributes(tmp_path / 'statepoint.1.h5')
    assert attrs['photon_birth_inheritance'] is None
