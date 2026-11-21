"""Tests of the <photon_birth_inheritance> setting: the XML round trip, the
refusals at export, the state point attribute and the reset between
openmc.lib sessions."""
import os
from pathlib import Path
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
