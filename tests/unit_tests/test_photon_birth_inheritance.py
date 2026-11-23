"""Tests of the <photon_birth_inheritance> setting: the XML round trip, the
refusals at export, the state point attribute, the reset between
openmc.lib sessions and the refusal of pulse-height tallies."""
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import openmc
import openmc.lib
import pytest

from tests.regression_tests import config


HALF_WIDTH = 6.0
SOURCE = (-2.1, 1.3, 0.9)
BORN_DIMENSION = (2, 2, 2)


def _settings(value, **kwargs):
    settings = openmc.Settings()
    settings.run_mode = 'fixed source'
    settings.particles = 10
    settings.batches = 1
    for name, item in kwargs.items():
        setattr(settings, name, item)
    if value is not None:
        settings.photon_birth_inheritance = value
    return settings


@pytest.mark.parametrize('value', [True, False])
def test_xml_round_trip(run_in_tmpdir, value):
    settings = _settings(value, photon_transport=True)
    settings.export_to_xml()

    assert openmc.Settings.from_xml(
        'settings.xml').photon_birth_inheritance is value

    elements = ET.parse('settings.xml').getroot().findall(
        'photon_birth_inheritance')
    assert len(elements) == 1
    assert elements[0].text == str(value).lower()

    # Through a model file as well
    model = openmc.Model(settings=settings)
    model.materials = openmc.Materials()
    model.geometry = openmc.Geometry([openmc.Cell(
        region=-openmc.Sphere(r=1.0, boundary_type='vacuum'))])
    model.export_to_model_xml('model.xml')
    model = openmc.Model.from_model_xml('model.xml')
    assert model.settings.photon_birth_inheritance is value


@pytest.mark.parametrize('text, value', [('true', True), ('1', True),
                                         ('false', False), ('0', False)])
def test_read_from_xml(text, value):
    root = ET.Element('settings')
    ET.SubElement(root, 'photon_birth_inheritance').text = text
    settings = openmc.Settings.from_xml_element(root)
    assert settings.photon_birth_inheritance is value


def test_absent_by_default(run_in_tmpdir):
    settings = _settings(None, photon_transport=True)
    assert settings.photon_birth_inheritance is None
    settings.export_to_xml()
    assert 'photon_birth_inheritance' not in Path('settings.xml').read_text()
    assert openmc.Settings.from_xml(
        'settings.xml').photon_birth_inheritance is None


def test_independent_of_secondary_birth_inheritance():
    settings = _settings(True, photon_transport=True)
    assert settings.secondary_birth_inheritance is None
    root = settings.to_xml_element()
    assert root.find('secondary_birth_inheritance') is None
    assert root.find('photon_birth_inheritance').text == 'true'

    settings = _settings(None, secondary_birth_inheritance=True)
    root = settings.to_xml_element()
    assert root.find('photon_birth_inheritance') is None
    assert openmc.Settings.from_xml_element(
        root).photon_birth_inheritance is None


@pytest.mark.parametrize('value', [1, 'true', 1.0])
def test_type_checked(value):
    settings = openmc.Settings()
    with pytest.raises(TypeError):
        settings.photon_birth_inheritance = value


@pytest.mark.parametrize('photon_transport', [None, False])
def test_refused_without_photon_transport(photon_transport):
    kwargs = {} if photon_transport is None else {
        'photon_transport': photon_transport}
    settings = _settings(True, **kwargs)
    with pytest.raises(ValueError, match='requires photon transport'):
        settings.to_xml_element()


def test_refused_in_multigroup_mode():
    settings = _settings(True, photon_transport=True,
                         energy_mode='multi-group')
    with pytest.raises(ValueError, match='multigroup'):
        settings.to_xml_element()
    settings.photon_transport = False
    with pytest.raises(ValueError):
        settings.to_xml_element()


@pytest.mark.parametrize('kwargs', [{}, {'photon_transport': False},
                                    {'energy_mode': 'multi-group'}])
def test_false_not_refused(kwargs):
    root = _settings(False, **kwargs).to_xml_element()
    assert root.find('photon_birth_inheritance').text == 'false'


# =============================================================================
# Runs
# =============================================================================

def _model(opt_in=None, particles=100, batches=2):
    """Iron cube with a 2 MeV neutron point source, photon transport and a
    birth mesh tally of photons"""
    iron = openmc.Material()
    iron.add_nuclide('Fe56', 1.0)
    iron.set_density('g/cm3', 7.874)
    h = HALF_WIDTH
    box = openmc.model.RectangularParallelepiped(-h, h, -h, h, -h, h,
                                                 boundary_type='vacuum')
    model = openmc.Model()
    model.materials = openmc.Materials([iron])
    model.geometry = openmc.Geometry([openmc.Cell(fill=iron, region=-box)])

    settings = model.settings
    settings.run_mode = 'fixed source'
    settings.particles = particles
    settings.batches = batches
    settings.photon_transport = True
    settings.cutoff = {'energy_neutron': 1.0e3}
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Point(SOURCE),
        energy=openmc.stats.Discrete([2.0e6], [1.0]))
    if opt_in is not None:
        settings.photon_birth_inheritance = opt_in

    mesh = openmc.RegularMesh()
    mesh.lower_left = (-h, -h, -h)
    mesh.upper_right = (h, h, h)
    mesh.dimension = BORN_DIMENSION
    born = openmc.Tally(name='photon mesh born')
    born.filters = [openmc.ParticleFilter(['photon']),
                    openmc.MeshBornFilter(mesh)]
    born.scores = ['flux']
    model.tallies = [born]
    return model


def _attribute(path):
    with h5py.File(path, 'r') as f:
        if 'photon_birth_inheritance' not in f.attrs:
            return None
        return int(f.attrs['photon_birth_inheritance'])


def _share_outside_source_bin(path):
    width = 2.0 * HALF_WIDTH / np.array(BORN_DIMENSION)
    i, j, k = (np.floor((np.array(SOURCE) + HALF_WIDTH) / width)).astype(int)
    b0 = i + BORN_DIMENSION[0] * (j + BORN_DIMENSION[1] * k)
    with openmc.StatePoint(path) as sp:
        flux = sp.get_tally(name='photon mesh born').sum.ravel()
    assert flux.sum() > 0.0
    return np.delete(flux, b0).sum() / flux.sum()


@pytest.mark.parametrize('opt_in', [None, False, True])
def test_statepoint_attribute(run_in_tmpdir, opt_in):
    """The attribute is written only when the setting is on"""
    path = _model(opt_in).run(openmc_exec=config['exe'])
    assert _attribute(path) == (1 if opt_in else None)


def test_lib_session_resets_setting(run_in_tmpdir):
    """A session started after one with the setting on, from inputs without
    it, runs with the setting off"""
    for directory, opt_in in (('on', True), ('absent', None)):
        os.mkdir(directory)
        os.chdir(directory)
        try:
            _model(opt_in).export_to_model_xml()
            openmc.lib.init(output=False)
            try:
                openmc.lib.run(output=False)
            finally:
                openmc.lib.finalize()
        finally:
            os.chdir('..')

    on = Path('on') / 'statepoint.2.h5'
    absent = Path('absent') / 'statepoint.2.h5'
    assert _attribute(on) == 1
    assert _share_outside_source_bin(on) == 0.0
    assert _attribute(absent) is None
    assert _share_outside_source_bin(absent) >= 1.0e-3


# =============================================================================
# Pulse-height tallies
# =============================================================================

# Pulse-height scoring finds the cell in which a photon, electron or positron
# was created from its birth cell, which the setting replaces, so a
# pulse-height score is a fatal error while the setting is on

PULSE_HEIGHT_REFUSAL = ('Photon birth inheritance cannot be combined with '
                        'pulse-height tallies.')


def _words(text):
    # The error message may be wrapped over lines
    return ' '.join(text.split())


def _pulse_height_model(opt_in=None, filters='cell energy', **kwargs):
    """The iron cube of _model() with a pulse-height tally"""
    model = _model(opt_in, particles=100, batches=1)
    for name, value in kwargs.items():
        setattr(model.settings, name, value)
    tally = openmc.Tally(name='pulse height')
    tally.filters = []
    if 'cell' in filters:
        tally.filters.append(openmc.CellFilter(
            list(model.geometry.get_all_cells().values())))
    if 'energy' in filters:
        tally.filters.append(openmc.EnergyFilter([0.0, 1.0e3, 1.0e5, 1.0e7]))
    tally.scores = ['pulse-height']
    model.tallies.append(tally)
    return model


def _export(model, form):
    if form == 'model.xml':
        model.export_to_model_xml()
    else:
        model.export_to_xml()


def _run_executable(directory='.'):
    return subprocess.run([config['exe']], cwd=directory, capture_output=True,
                          text=True, timeout=600)


@pytest.mark.parametrize('form', ['model.xml', 'separate files'])
@pytest.mark.parametrize('filters', ['cell energy', 'energy', ''])
def test_executable_refuses_pulse_height(run_in_tmpdir, form, filters):
    _export(_pulse_height_model(True, filters), form)
    result = _run_executable()
    assert result.returncode != 0
    assert PULSE_HEIGHT_REFUSAL in _words(result.stdout + result.stderr)
    # Refused while reading the inputs: no transport and no state point
    assert not list(Path('.').glob('statepoint.*.h5'))


@pytest.mark.parametrize('form', ['model.xml', 'separate files'])
@pytest.mark.parametrize('opt_in, kwargs', [
    (None, {}), (False, {}), (None, {'secondary_birth_inheritance': True}),
    (False, {'secondary_birth_inheritance': True})],
    ids=['absent', 'false', 'absent-secondary', 'false-secondary'])
def test_executable_accepts_pulse_height_without_setting(run_in_tmpdir, form,
                                                         opt_in, kwargs):
    _export(_pulse_height_model(opt_in, **kwargs), form)
    result = _run_executable()
    assert result.returncode == 0, result.stdout + result.stderr
    assert PULSE_HEIGHT_REFUSAL not in _words(result.stdout + result.stderr)
    with openmc.StatePoint('statepoint.1.h5') as sp:
        tally = sp.get_tally(name='pulse height')
        assert tally.scores == ['pulse-height']
        assert tally.sum.sum() > 0.0


def test_executable_refusal_independent_of_secondary_setting(run_in_tmpdir):
    # Refused with <secondary_birth_inheritance> off as well as on
    for value in (False, True):
        os.mkdir(str(value))
        _pulse_height_model(True, secondary_birth_inheritance=value
                            ).export_to_model_xml(str(value))
        result = _run_executable(str(value))
        assert result.returncode != 0
        assert PULSE_HEIGHT_REFUSAL in _words(result.stdout + result.stderr)


# The C API path (openmc_tally_set_scores). A fatal error ends the process, so
# each case runs openmc.lib in a child process. The child prints a marker
# after each step; a refused step prints none.

_LIB_SCRIPT = textwrap.dedent("""
    import sys
    import openmc.lib

    def step(name):
        print(name, flush=True)

    for directory, order in zip(sys.argv[1::2], sys.argv[2::2]):
        openmc.lib.init(args=['-s', '1', directory], output=False)
        step('init ' + directory)
        if order != 'no tally':
            tally = openmc.lib.Tally()
            energy = openmc.lib.EnergyFilter([0.0, 1.0e3, 1.0e7])
            if order == 'filters first':
                tally.filters = [energy]
                step('filters set')
            tally.scores = ['pulse-height']
            step('scores set ' + tally.type)
            if order == 'scores first':
                tally.filters = [energy]
                step('filters set')
        openmc.lib.finalize()
        step('finalized ' + directory)
""")


def _lib_child(*sessions):
    """Run openmc.lib sessions in a child process, one per (directory,
    order) pair, each directory holding a model.xml"""
    Path('child.py').write_text(_LIB_SCRIPT)
    env = dict(os.environ)
    package_root = str(Path(openmc.__file__).resolve().parent.parent)
    env['PYTHONPATH'] = os.pathsep.join(
        [package_root] + ([env['PYTHONPATH']] if 'PYTHONPATH' in env else []))
    args = [item for session in sessions for item in session]
    result = subprocess.run([sys.executable, 'child.py', *args],
                            capture_output=True, text=True, env=env,
                            timeout=600)
    return result, result.stdout.splitlines()


def _write_model(directory, opt_in, pulse_height=False):
    os.mkdir(directory)
    model = (_pulse_height_model(opt_in) if pulse_height
             else _model(opt_in, particles=100, batches=1))
    model.export_to_model_xml(directory)


@pytest.mark.parametrize('order', ['filters first', 'scores first',
                                   'no filters'])
def test_lib_refuses_pulse_height(run_in_tmpdir, order):
    _write_model('on', True)
    result, steps = _lib_child(('on', order))
    assert result.returncode != 0
    assert PULSE_HEIGHT_REFUSAL in _words(result.stdout + result.stderr)
    assert 'init on' in steps
    assert not any(step.startswith('scores set') for step in steps)


@pytest.mark.parametrize('opt_in', [None, False])
@pytest.mark.parametrize('order', ['filters first', 'scores first',
                                   'no filters'])
def test_lib_accepts_pulse_height_without_setting(run_in_tmpdir, opt_in,
                                                  order):
    _write_model('off', opt_in)
    result, steps = _lib_child(('off', order))
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'scores set pulse-height' in steps
    assert 'finalized off' in steps


def test_lib_refusal_follows_the_session_setting(run_in_tmpdir):
    """A pulse-height tally accepted in a session without the setting is
    refused in a later session with it, and accepted again after a session
    with it ends"""
    _write_model('off', False, pulse_height=True)
    _write_model('on', True)
    _write_model('absent', None)

    # The setting on after a session in which a pulse-height tally, read from
    # the inputs and made through the C API, was accepted
    result, steps = _lib_child(('off', 'filters first'),
                               ('on', 'filters first'))
    assert result.returncode != 0
    assert PULSE_HEIGHT_REFUSAL in _words(result.stdout + result.stderr)
    assert steps[:4] == ['init off', 'filters set', 'scores set pulse-height',
                         'finalized off']
    assert steps[4:] == ['init on', 'filters set']

    # The setting off after a session with it on
    result, steps = _lib_child(('on', 'no tally'), ('absent', 'scores first'))
    assert result.returncode == 0, result.stdout + result.stderr
    assert steps == ['init on', 'finalized on', 'init absent',
                     'scores set pulse-height', 'filters set',
                     'finalized absent']


# openmc_simulation_init() refuses as well, with the setting on, a tally made
# pulse-height by openmc_tally_set_type() without a pulse-height score, and the
# pulse-height cells that a session leaves in the process. Each session of the
# child runs the listed actions after openmc.lib.init().

_INIT_SCRIPT = textwrap.dedent("""
    import sys
    import openmc.lib

    def step(name):
        # A simulation writes to standard output as well
        print('step: ' + name, flush=True)

    for directory, actions in zip(sys.argv[1::2], sys.argv[2::2]):
        openmc.lib.init(args=['-s', '1', directory], output=False)
        step('init ' + directory)
        for action in actions.split(','):
            if action == 'set type':
                tally = openmc.lib.Tally()
                tally.scores = ['flux']
                tally.type = 'pulse-height'
                step('type set ' + tally.type)
            elif action == 'pulse-height scores':
                tally = openmc.lib.Tally()
                tally.scores = ['pulse-height']
                step('scores set ' + tally.type)
            elif action == 'run':
                openmc.lib.simulation_init()
                step('simulation initialized')
                for _ in openmc.lib.iter_batches():
                    pass
                openmc.lib.simulation_finalize()
                step('run done')
        openmc.lib.finalize()
        step('finalized ' + directory)
""")


def _init_child(*sessions):
    Path('init_child.py').write_text(_INIT_SCRIPT)
    env = dict(os.environ)
    package_root = str(Path(openmc.__file__).resolve().parent.parent)
    env['PYTHONPATH'] = os.pathsep.join(
        [package_root] + ([env['PYTHONPATH']] if 'PYTHONPATH' in env else []))
    args = [item for session in sessions for item in session]
    result = subprocess.run([sys.executable, 'init_child.py', *args],
                            capture_output=True, text=True, env=env,
                            timeout=600)
    steps = [line[len('step: '):] for line in result.stdout.splitlines()
             if line.startswith('step: ')]
    return result, steps


def _refused(result):
    return (result.returncode != 0 and PULSE_HEIGHT_REFUSAL in
            _words(result.stdout + result.stderr))


def test_simulation_init_refuses_tally_type(run_in_tmpdir):
    """A tally made pulse-height by its type alone is refused when the
    simulation starts"""
    _write_model('on', True)
    result, steps = _init_child(('on', 'set type,run'))
    assert _refused(result)
    assert steps == ['init on', 'type set pulse-height']


@pytest.mark.parametrize('opt_in', [None, False])
def test_simulation_init_accepts_tally_type_without_setting(run_in_tmpdir,
                                                            opt_in):
    _write_model('off', opt_in)
    result, steps = _init_child(('off', 'set type,run'))
    assert result.returncode == 0, result.stdout + result.stderr
    assert steps == ['init off', 'type set pulse-height',
                     'simulation initialized', 'run done', 'finalized off']


def test_simulation_init_refuses_cells_of_earlier_session(run_in_tmpdir):
    """With the setting on, a run in the same process as an earlier session
    with a pulse-height tally is refused, although it has no pulse-height
    tally: the pulse-height cells of that session remain"""
    _write_model('ph', False, pulse_height=True)
    _write_model('lib', False)
    _write_model('on', True)

    # A pulse-height tally read from the inputs
    result, steps = _init_child(('ph', 'run'), ('on', 'run'))
    assert _refused(result)
    assert steps == ['init ph', 'simulation initialized', 'run done',
                     'finalized ph', 'init on']

    # A pulse-height tally made through the C API, never run
    result, steps = _init_child(('lib', 'pulse-height scores'), ('on', 'run'))
    assert _refused(result)
    assert steps == ['init lib', 'scores set pulse-height', 'finalized lib',
                     'init on']


@pytest.mark.parametrize('first', ['ph', 'lib'])
def test_later_session_without_setting_accepted(run_in_tmpdir, first):
    """The pulse-height cells left by an earlier session are refused only with
    the setting on"""
    _write_model('ph', False, pulse_height=True)
    _write_model('lib', None)
    _write_model('off', False)
    actions = 'run' if first == 'ph' else 'pulse-height scores'
    result, steps = _init_child((first, actions), ('off', 'run'))
    assert result.returncode == 0, result.stdout + result.stderr
    assert steps[-4:] == ['init off', 'simulation initialized', 'run done',
                          'finalized off']


def test_later_session_with_setting_after_other_session_accepted(
        run_in_tmpdir):
    """With the setting on, a run after an earlier session without any
    pulse-height tally is accepted"""
    _write_model('off', False)
    _write_model('on', True)
    result, steps = _init_child(('off', 'run'), ('on', 'run'))
    assert result.returncode == 0, result.stdout + result.stderr
    assert steps == ['init off', 'simulation initialized', 'run done',
                     'finalized off', 'init on', 'simulation initialized',
                     'run done', 'finalized on']


def test_docstring_states_pulse_height_restriction():
    doc = _words(openmc.Settings.__doc__)
    start = doc.index('photon_birth_inheritance : bool')
    end = doc.index('photon_transport : bool', start)
    assert 'cannot be combined with pulse-height tallies' in doc[start:end]
