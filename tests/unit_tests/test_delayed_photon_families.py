"""Tests for delayed photon families (Settings.delayed_photon_families)."""
import math
import os

import h5py
import lxml.etree as ET
import numpy as np
import openmc
import pytest

from tests.regression_tests import config


LAMBDA_1 = 69.31471805599453
LAMBDA_2 = 0.6931471805599453
# Production windows about the 10 MeV and 11 MeV lines of the families
LINES = [9.999e6, 1.0001e7, 1.0999e7, 1.1001e7]


def _family(**kwargs):
    args = dict(decay_constant=LAMBDA_1, yield_=1.0,
                energy=openmc.stats.Discrete([1.0e7], [1.0]),
                nuclides=['U235'])
    args.update(kwargs)
    return openmc.DelayedPhotonFamily(**args)


def _settings_on():
    settings = openmc.Settings()
    settings.photon_transport = True
    settings.delayed_photon_scaling = False
    settings.delayed_photon_families = [_family()]
    return settings


# ----------------------------------------------------------------------------
# Python API


def test_family_attributes():
    energy = openmc.stats.Discrete([1.0e7, 1.1e7], [0.25, 0.75])
    family = openmc.DelayedPhotonFamily(LAMBDA_2, 0.75, energy,
                                        ('U235', 'U238'))
    assert family.decay_constant == LAMBDA_2
    assert family.yield_ == 0.75
    assert family.energy is energy
    assert family.nuclides == ['U235', 'U238']
    assert openmc.DelayedPhotonFamily(1.0, 1.0, energy).nuclides is None


@pytest.mark.parametrize('name,value', [
    ('decay_constant', 0.0), ('decay_constant', -1.0),
    ('decay_constant', math.inf), ('decay_constant', math.nan),
    ('yield_', 0.0), ('yield_', -1.0), ('yield_', math.inf),
    ('yield_', math.nan), ('nuclides', []),
])
def test_family_rejects_value(name, value):
    with pytest.raises(ValueError):
        _family(**{name: value})
    family = _family()
    with pytest.raises(ValueError):
        setattr(family, name, value)


@pytest.mark.parametrize('name,value', [
    ('decay_constant', '1.0'), ('yield_', '1.0'), ('energy', 1.0e7),
    ('energy', openmc.stats.Isotropic()), ('nuclides', [235]),
])
def test_family_rejects_type(name, value):
    with pytest.raises(TypeError):
        _family(**{name: value})


def test_family_rejects_bare_string():
    # A bare str is an iterable of str: it would split into characters
    with pytest.raises(TypeError, match='not a str'):
        _family(nuclides='U235')
    family = _family()
    with pytest.raises(TypeError, match='not a str'):
        family.nuclides = 'U235'
    assert family.nuclides == ['U235']
    assert _family(nuclides=('U235',)).nuclides == ['U235']


@pytest.mark.parametrize('nuclides', [
    ['U235', 'U235'], ['U235', 'U238', 'U235'], ('U238', 'U235', 'U238'),
])
def test_family_rejects_duplicate_nuclide(nuclides):
    with pytest.raises(ValueError, match='more than once'):
        _family(nuclides=nuclides)
    family = _family()
    with pytest.raises(ValueError, match='more than once'):
        family.nuclides = nuclides
    assert family.nuclides == ['U235']


def test_settings_rejects_other_types():
    settings = openmc.Settings()
    with pytest.raises(TypeError):
        settings.delayed_photon_families = [1.0]
    with pytest.raises(TypeError):
        settings.delayed_photon_families.append('family')


def test_settings_default_is_off():
    settings = openmc.Settings()
    assert len(settings.delayed_photon_families) == 0
    elem = settings.to_xml_element()
    assert elem.find('delayed_photon_families') is None


@pytest.mark.parametrize('scaling', [None, True, False])
@pytest.mark.parametrize('photon_transport', [None, True, False])
def test_empty_list_writes_nothing(scaling, photon_transport):
    # An empty list is the option off: no element and no refusal, whatever
    # the photon settings
    settings = openmc.Settings()
    if photon_transport is not None:
        settings.photon_transport = photon_transport
    if scaling is not None:
        settings.delayed_photon_scaling = scaling
    settings.delayed_photon_families = [_family()]
    settings.delayed_photon_families = []
    elem = settings.to_xml_element()
    assert elem.find('delayed_photon_families') is None


def test_xml_round_trip(run_in_tmpdir):
    families = [
        _family(decay_constant=LAMBDA_1, yield_=1.0,
                energy=openmc.stats.Discrete([1.0e7], [1.0])),
        _family(decay_constant=6.931471805599453e-10, yield_=1/3,
                energy=openmc.stats.Discrete([1.6337e6, 6.129e6],
                                             [0.9935, 0.0065]),
                nuclides=None),
        _family(decay_constant=0.1, yield_=2.5e-3,
                energy=openmc.stats.Uniform(1.0e6, 2.0e6),
                nuclides=['U235', 'Pu239']),
        _family(decay_constant=1.0e-3, yield_=0.75,
                energy=openmc.stats.Tabular([1.0e5, 1.0e6, 3.0e6],
                                            [0.0, 2.0, 1.0], 'linear-linear')),
    ]
    settings = openmc.Settings()
    settings.photon_transport = True
    settings.delayed_photon_scaling = False
    settings.delayed_photon_families = families
    settings.export_to_xml('settings.xml')

    root = ET.parse('settings.xml').getroot()
    elems = root.findall('delayed_photon_families')
    assert len(elems) == 1
    fam_elems = elems[0].findall('family')
    assert len(fam_elems) == len(families)
    # A family without nuclides has no attribute (every fissionable nuclide)
    assert 'nuclides' not in fam_elems[1].attrib
    assert fam_elems[2].get('nuclides').split() == ['U235', 'Pu239']
    assert all(f.find('energy') is not None for f in fam_elems)

    new = openmc.Settings.from_xml('settings.xml')
    assert new.delayed_photon_scaling is False
    assert len(new.delayed_photon_families) == len(families)
    for a, b in zip(families, new.delayed_photon_families):
        assert isinstance(b, openmc.DelayedPhotonFamily)
        # Exact: the decay constants and yields are written by repr
        assert b.decay_constant == a.decay_constant
        assert b.yield_ == a.yield_
        assert b.nuclides == a.nuclides
        assert type(b.energy) is type(a.energy)
    for i in (0, 1):
        new_e = new.delayed_photon_families[i].energy
        old_e = families[i].energy
        np.testing.assert_array_equal(new_e.x, old_e.x)
        np.testing.assert_array_equal(new_e.p, old_e.p)
    assert new.delayed_photon_families[2].energy.a == 1.0e6
    assert new.delayed_photon_families[2].energy.b == 2.0e6
    np.testing.assert_array_equal(new.delayed_photon_families[3].energy.x,
                                  [1.0e5, 1.0e6, 3.0e6])


def _refusal_settings(change):
    settings = _settings_on()
    change(settings)
    return settings


@pytest.mark.parametrize('change,message', [
    (lambda s: setattr(s, 'photon_transport', False), 'photon transport'),
    (lambda s: setattr(s, '_photon_transport', None), 'photon transport'),
    (lambda s: setattr(s, '_delayed_photon_scaling', None),
     'delayed_photon_scaling'),
    (lambda s: setattr(s, 'delayed_photon_scaling', True),
     'delayed_photon_scaling'),
    (lambda s: setattr(s, 'use_decay_photons', True), 'use_decay_photons'),
    (lambda s: setattr(s, 'energy_mode', 'multi-group'), 'multigroup'),
])
def test_export_refusals(change, message):
    settings = _refusal_settings(change)
    with pytest.raises(ValueError, match=message):
        settings.to_xml_element()


def test_export_on():
    elem = _settings_on().to_xml_element()
    families = elem.find('delayed_photon_families')
    assert families is not None
    family = families.find('family')
    assert float(family.get('decay_constant')) == LAMBDA_1
    assert float(family.get('yield')) == 1.0
    assert family.get('nuclides') == 'U235'


# ----------------------------------------------------------------------------
# Runs: refusals of the executable and the state point record


def _model(material='U235', families=True):
    model = openmc.Model()
    fuel = openmc.Material()
    if material == 'U235':
        fuel.add_nuclide('U235', 1.0)
        fuel.set_density('g/cm3', 18.75)
    elif material == 'UO2':
        fuel.add_nuclide('U235', 1.0)
        fuel.add_nuclide('O16', 2.0)
        fuel.set_density('g/cm3', 10.5)
    elif material == 'mixed':
        fuel.add_nuclide('U235', 0.3)
        fuel.add_nuclide('U238', 0.3)
        fuel.add_nuclide('O16', 0.4)
        fuel.set_density('g/cm3', 10.0)
    model.materials.append(fuel)
    sphere = openmc.Sphere(r=4.0, boundary_type='vacuum')
    cell = openmc.Cell(fill=fuel, region=-sphere)
    model.geometry = openmc.Geometry([cell])

    settings = model.settings
    settings.run_mode = 'fixed source'
    settings.particles = 100
    settings.batches = 1
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Point(),
        energy=openmc.stats.Discrete([1.0e6], [1.0]))
    settings.photon_transport = True
    settings.electron_treatment = 'led'
    settings.delayed_photon_scaling = False
    settings.cutoff = {'time_neutron': 1.0e-6}
    if families:
        settings.delayed_photon_families = [_family()]
    return model


def _run(model, edit=None):
    model.export_to_xml()
    if edit is not None:
        tree = ET.parse('settings.xml')
        edit(tree.getroot())
        tree.write('settings.xml')
    openmc.run(openmc_exec=config['exe'], event_based=config['event'])


def _set_text(tag, text):
    def edit(root):
        node = root.find(tag)
        if node is None:
            node = ET.SubElement(root, tag)
        node.text = text
    return edit


def _remove(tag):
    def edit(root):
        for node in root.findall(tag):
            node.getparent().remove(node)
    return edit


def _family_attr(name, value):
    def edit(root):
        family = root.find('delayed_photon_families/family')
        if value is None:
            del family.attrib[name]
        else:
            family.set(name, value)
    return edit


def _family_energy_removed(root):
    family = root.find('delayed_photon_families/family')
    family.remove(family.find('energy'))


def _multigroup(root):
    _set_text('energy_mode', 'multi-group')(root)
    _set_text('photon_transport', 'false')(root)


@pytest.mark.parametrize('edit,message', [
    (_remove('delayed_photon_scaling'), 'delayed_photon_scaling'),
    (_set_text('delayed_photon_scaling', 'true'), 'delayed_photon_scaling'),
    (_set_text('photon_transport', 'false'), 'photon transport'),
    (_set_text('use_decay_photons', 'true'), 'use_decay_photons'),
    (_multigroup, 'multigroup'),
    (_family_attr('decay_constant', '0.0'), 'decay constant'),
    (_family_attr('decay_constant', '-1.0'), 'decay constant'),
    (_family_attr('decay_constant', 'inf'), 'decay constant'),
    (_family_attr('decay_constant', None), 'decay_constant'),
    (_family_attr('yield', '-1.0'), 'yield'),
    (_family_attr('yield', '0.0'), 'yield'),
    (_family_attr('yield', None), 'yield'),
    (_family_energy_removed, 'energy distribution'),
    (_family_attr('nuclides', 'O16'), 'not present in any material'),
    (_family_attr('nuclides', ''), 'is empty'),
    (_family_attr('nuclides', '   '), 'is empty'),
], ids=['scaling-absent', 'scaling-true', 'photon-transport-off',
        'decay-photons', 'multigroup', 'decay-constant-zero',
        'decay-constant-negative', 'decay-constant-inf',
        'decay-constant-missing', 'yield-negative', 'yield-zero',
        'yield-missing', 'energy-missing', 'nuclide-absent',
        'nuclides-empty', 'nuclides-blank'])
def test_executable_refusals(run_in_tmpdir, edit, message):
    with pytest.raises(RuntimeError, match=message):
        _run(_model(), edit)


@pytest.mark.parametrize('names', ['U235 U235', 'U235 U238 U235',
                                   'U238 U235 U238'])
def test_executable_refuses_duplicate_nuclide(run_in_tmpdir, names):
    # Written past the Python check: the executable refuses a nuclide listed
    # twice in one family instead of doubling its yield
    with pytest.raises(RuntimeError, match='listed more than once'):
        _run(_model('mixed'), _family_attr('nuclides', names))


def test_executable_accepts_distinct_nuclides(run_in_tmpdir):
    # The same nuclides, each once, run
    model = _model('mixed')
    model.tallies = [_production_tally(LINES[:2])]
    _run(model, _family_attr('nuclides', 'U238 U235'))
    with h5py.File('statepoint.1.h5', 'r') as sp:
        names = sp['delayed_photon_families/nuclides'][()][0]
    names = names.decode() if isinstance(names, bytes) else names
    assert sorted(names.split()) == ['U235', 'U238']


def test_executable_refuses_nonfissionable(run_in_tmpdir):
    model = _model('UO2')
    model.settings.delayed_photon_families = [_family(nuclides=['O16'])]
    with pytest.raises(RuntimeError, match='not fissionable'):
        _run(model)


def test_executable_refuses_pulse_height(run_in_tmpdir):
    model = _model()
    tally = openmc.Tally()
    tally.filters = [openmc.CellFilter(list(model.geometry.get_all_cells()))]
    tally.scores = ['pulse-height']
    model.tallies = [tally]
    with pytest.raises(RuntimeError, match='pulse-height'):
        _run(model)


def test_executable_refuses_energy_above_data(run_in_tmpdir):
    model = _model()
    model.settings.delayed_photon_families = [
        _family(energy=openmc.stats.Discrete([1.0e13], [1.0]))]
    with pytest.raises(RuntimeError, match='photon data range'):
        _run(model)


def _production_tally(windows):
    tally = openmc.Tally(name='production')
    tally.filters = [openmc.ParticleFilter(['neutron']),
                     openmc.ParticleProductionFilter(['photon'], windows)]
    tally.scores = ['events']
    return tally


@pytest.mark.parametrize('on', [True, False])
def test_statepoint_group(run_in_tmpdir, on):
    model = _model('mixed', families=on)
    if on:
        # The second family lists no nuclide: it is attached to every
        # fissionable nuclide of the model (U235, U238), never to O16
        model.settings.delayed_photon_families = [
            _family(decay_constant=LAMBDA_1, yield_=1.0, nuclides=['U235']),
            _family(decay_constant=LAMBDA_2, yield_=0.5, nuclides=None,
                    energy=openmc.stats.Discrete([1.1e7], [1.0])),
        ]
    windows = [9.999e6, 1.0001e7, 1.0999e7, 1.1001e7]
    model.tallies = [_production_tally(windows)]
    _run(model)

    with h5py.File('statepoint.1.h5', 'r') as sp:
        assert ('delayed_photon_families' in sp) == on
        if on:
            group = sp['delayed_photon_families']
            assert sorted(group.keys()) == ['decay_constant', 'nuclides',
                                            'yield']
            assert group['decay_constant'][()].tolist() == [LAMBDA_1, LAMBDA_2]
            assert group['yield'][()].tolist() == [1.0, 0.5]
            nuclides = [n.decode() if isinstance(n, bytes) else n
                        for n in group['nuclides'][()]]
            assert nuclides[0].split() == ['U235']
            assert sorted(nuclides[1].split()) == ['U235', 'U238']
    with openmc.StatePoint('statepoint.1.h5') as sp:
        sum_ = sp.get_tally(name='production').sum.ravel()
    # Bins 0 and 2 are the two line windows; bin 1 lies between them
    if on:
        assert sum_[0] > 0.0 and sum_[2] > 0.0
    else:
        assert np.all(sum_ == 0.0)
    assert sum_[1] == 0.0


# ----------------------------------------------------------------------------
# Runs: the emission time, the energy importance weight and re-initialization


def _fission_tally():
    tally = openmc.Tally(name='fission')
    tally.filters = [openmc.ParticleFilter(['neutron'])]
    tally.nuclides = ['U235']
    tally.scores = ['fission']
    tally.estimator = 'collision'
    return tally


def _sums(path):
    with openmc.StatePoint(path) as sp:
        production = sp.get_tally(name='production').sum.ravel()
        fission = sp.get_tally(name='fission').sum.ravel()[0]
    return production, fission


# Neutrons start at 10 s; the family decays within ~1e-12 s, so every delayed
# photon is emitted just after 10 s on the parent's clock
SOURCE_TIME = 10.0
EMISSION_BINS = [0.0, SOURCE_TIME, SOURCE_TIME + 1.0e-3, 1.0e300]


def _clock_model(time_photon):
    model = _model()
    settings = model.settings
    settings.particles = 2000
    settings.batches = 2
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Point(),
        energy=openmc.stats.Discrete([1.0e6], [1.0]),
        time=openmc.stats.Discrete([SOURCE_TIME], [1.0]))
    settings.cutoff = {'time_neutron': SOURCE_TIME + 1.0e-6,
                       'time_photon': time_photon}
    settings.delayed_photon_families = [_family(decay_constant=1.0e12)]

    first_flight = openmc.Tally(name='first flight')
    first_flight.filters = [
        openmc.ParticleFilter(['photon']),
        openmc.CollisionFilter([0]),
        openmc.EnergyFilter(LINES[:2]),
        openmc.TimeFilter(EMISSION_BINS),
    ]
    first_flight.scores = ['flux']
    model.tallies = [_production_tally(LINES[:2]), _fission_tally(),
                     first_flight]
    return model


def test_emission_time_on_parent_clock(run_in_tmpdir):
    # The emission time is the parent's clock plus the sampled delay: every
    # first-flight line photon lies in [10 s, 10 s + 1 ms), none before 10 s
    _run(_clock_model(time_photon=20.0))
    production, fission = _sums('statepoint.2.h5')
    with openmc.StatePoint('statepoint.2.h5') as sp:
        first_flight = sp.get_tally(name='first flight').sum.ravel()
    assert fission > 0.0
    assert abs(production[0]/fission - 1.0) <= 0.1
    assert first_flight[0] == 0.0
    assert first_flight[1] > 0.0
    assert first_flight[2] == 0.0


def test_emission_time_cutoff_on_parent_clock(run_in_tmpdir):
    # A photon time cutoff of 5 s lies after every delay but before every
    # emission time (10 s plus the delay): no delayed photon is created
    _run(_clock_model(time_photon=5.0))
    production, fission = _sums('statepoint.2.h5')
    assert fission > 0.0
    assert np.all(production == 0.0)


def test_biased_energy_carries_importance_weight(run_in_tmpdir):
    # Two equal lines sampled with bias 0.9 and 0.1: each photon carries the
    # weight p/bias (5/9 and 5), so the weighted production per fission is
    # the unbiased 0.5 per line; without the weight it would be 0.9 and 0.1
    model = _model()
    model.settings.particles = 4000
    model.settings.batches = 2
    energy = openmc.stats.Discrete([1.0e7, 1.1e7], [0.5, 0.5],
                                   bias=[0.9, 0.1])
    model.settings.delayed_photon_families = [
        _family(decay_constant=LAMBDA_2, energy=energy)]
    model.tallies = [_production_tally(LINES), _fission_tally()]
    _run(model)
    production, fission = _sums('statepoint.2.h5')
    assert fission > 0.0
    assert production[1] == 0.0
    assert abs(production[0]/fission - 0.5) <= 0.1
    assert abs(production[2]/fission - 0.5) <= 0.1


def _lib_run(name):
    import openmc.lib
    args = ['-s', '1']
    if config['event']:
        args.append('--event')
    openmc.lib.init(args, output=False)
    try:
        openmc.lib.run(output=False)
    finally:
        openmc.lib.finalize()
    os.rename('statepoint.2.h5', name)
    production, fission = _sums(name)
    with h5py.File(name, 'r') as sp:
        if 'delayed_photon_families' in sp:
            n_families = len(sp['delayed_photon_families/decay_constant'][()])
        else:
            n_families = None
    return production, fission, n_families


def test_lib_reinitialization(run_in_tmpdir):
    # Two initializations of the same model in one process give the same
    # result and one family; a third without families has none
    model = _model()
    model.settings.particles = 1000
    model.settings.batches = 2
    model.settings.delayed_photon_families = [
        _family(decay_constant=LAMBDA_2)]
    model.tallies = [_production_tally(LINES[:2]), _fission_tally()]
    model.export_to_xml()

    first = _lib_run('first.h5')
    second = _lib_run('second.h5')
    assert first[2] == 1 and second[2] == 1
    assert first[1] > 0.0 and first[0][0] > 0.0
    np.testing.assert_array_equal(second[0], first[0])
    assert second[1] == first[1]

    model.settings.delayed_photon_families = []
    model.export_to_xml()
    off = _lib_run('off.h5')
    assert off[2] is None
    assert off[1] > 0.0
    assert np.all(off[0] == 0.0)
