from collections.abc import Iterable
from math import isfinite
from numbers import Real

import lxml.etree as ET

import openmc.checkvalue as cv
from openmc.stats import Univariate
from .mixin import EqualityMixin
from ._xml import get_elem_list, get_text


class DelayedPhotonFamily(EqualityMixin):
    """A family of delayed fission photons emitted with a sampled delay.

    At every neutron collision with a nuclide the family is attached to, the
    expected number of photons emitted is the yield times the ratio of the
    fission and total cross sections of that nuclide. Each photon is emitted
    at the collision site, isotropically, with the neutron's weight, after a
    delay sampled from an exponential distribution with the family's decay
    constant. A photon whose emission time exceeds the photon time cutoff is
    not created.

    Delayed photon families require photon transport and
    :attr:`Settings.delayed_photon_scaling` set to False.

    .. versionadded:: 0.16.1

    Parameters
    ----------
    decay_constant : float
        Decay constant of the family in [1/s]
    yield_ : float
        Number of photons emitted per fission of a listed nuclide. The yield
        does not depend on the energy of the incident neutron.
    energy : openmc.stats.Univariate
        Energy distribution of the emitted photons in [eV]
    nuclides : iterable of str, optional
        Nuclides whose fissions emit photons of this family, each listed once.
        If not given, every fissionable nuclide in the model emits them.

    Attributes
    ----------
    decay_constant : float
        Decay constant of the family in [1/s]
    yield_ : float
        Number of photons emitted per fission of a listed nuclide
    energy : openmc.stats.Univariate
        Energy distribution of the emitted photons in [eV]
    nuclides : list of str or None
        Nuclides whose fissions emit photons of this family

    """

    def __init__(self, decay_constant: float, yield_: float,
                 energy: Univariate, nuclides: Iterable[str] | None = None):
        self.decay_constant = decay_constant
        self.yield_ = yield_
        self.energy = energy
        self.nuclides = nuclides

    def __repr__(self):
        string = 'DelayedPhotonFamily\n'
        string += '{: <16}=\t{}\n'.format('\tDecay constant',
                                          self._decay_constant)
        string += '{: <16}=\t{}\n'.format('\tYield', self._yield)
        string += '{: <16}=\t{}\n'.format('\tEnergy', self._energy)
        string += '{: <16}=\t{}\n'.format('\tNuclides', self._nuclides)
        return string

    @property
    def decay_constant(self) -> float:
        return self._decay_constant

    @decay_constant.setter
    def decay_constant(self, decay_constant: float):
        cv.check_type('decay constant', decay_constant, Real)
        if not isfinite(decay_constant) or decay_constant <= 0.0:
            raise ValueError('The decay constant of a delayed photon family '
                             f'must be finite and positive, not '
                             f'{decay_constant}.')
        self._decay_constant = decay_constant

    @property
    def yield_(self) -> float:
        return self._yield

    @yield_.setter
    def yield_(self, yield_: float):
        cv.check_type('yield', yield_, Real)
        if not isfinite(yield_) or yield_ <= 0.0:
            raise ValueError('The yield of a delayed photon family must be '
                             f'finite and positive, not {yield_}.')
        self._yield = yield_

    @property
    def energy(self) -> Univariate:
        return self._energy

    @energy.setter
    def energy(self, energy: Univariate):
        cv.check_type('energy distribution', energy, Univariate)
        self._energy = energy

    @property
    def nuclides(self) -> list[str] | None:
        return self._nuclides

    @nuclides.setter
    def nuclides(self, nuclides: Iterable[str] | None):
        if nuclides is not None:
            if isinstance(nuclides, str):
                raise TypeError('The nuclides of a delayed photon family must '
                                'be an iterable of str, not a str '
                                f'({nuclides!r}); pass a list of names, '
                                "e.g. ['U235'].")
            cv.check_type('nuclides', nuclides, Iterable, str)
            nuclides = list(nuclides)
            if not nuclides:
                raise ValueError('The nuclides of a delayed photon family '
                                 'must not be an empty list; use None for '
                                 'every fissionable nuclide.')
            seen = set()
            for name in nuclides:
                if name in seen:
                    raise ValueError(f'Nuclide {name} is listed more than '
                                     'once in a delayed photon family.')
                seen.add(name)
        self._nuclides = nuclides

    def to_xml_element(self) -> ET.Element:
        """Return XML representation of the delayed photon family

        Returns
        -------
        element : lxml.etree._Element
            XML element containing the delayed photon family

        """
        element = ET.Element('family')
        element.set('decay_constant', str(self.decay_constant))
        element.set('yield', str(self.yield_))
        if self.nuclides is not None:
            element.set('nuclides', ' '.join(self.nuclides))
        element.append(self.energy.to_xml_element('energy'))
        return element

    @classmethod
    def from_xml_element(cls, elem: ET.Element) -> 'DelayedPhotonFamily':
        """Generate a delayed photon family from an XML element

        Parameters
        ----------
        elem : lxml.etree._Element
            XML element

        Returns
        -------
        openmc.DelayedPhotonFamily
            Delayed photon family generated from the XML element

        """
        decay_constant = float(get_text(elem, 'decay_constant'))
        yield_ = float(get_text(elem, 'yield'))
        nuclides = get_elem_list(elem, 'nuclides', str)
        energy = Univariate.from_xml_element(elem.find('energy'))
        return cls(decay_constant, yield_, energy, nuclides)
