"""The coupling terms that run on cpu only are listed as reference only, so their status names cpu alone."""

from importlib import import_module

import pytest

import neuron_sim as ns
from neuron_sim.coupling import solver
from neuron_sim.ops.operator import STATUS_DEVICES


def test_six_terms_are_listed():
    assert solver._REFERENCE_ONLY == ('mpm_fem_coupling', 'mpm_fem_heat_exchange', 'mpm_pbd_exchange',
                                      'sph_fem_heat_exchange', 'sph_mpm_drag', 'sph_mpm_heat_exchange')


@pytest.mark.parametrize('name', solver._REFERENCE_ONLY)
def test_cpu_only_term_is_reference(name):
    operator = ns.ops.get(name)
    assert operator.status == 'reference'
    assert operator.verified == 'reference only'
    assert STATUS_DEVICES[operator.status] == ('cpu',)


@pytest.mark.parametrize('name', solver._REFERENCE_ONLY)
def test_declaration_matches_the_catalogue(name):
    declared = import_module(f'neuron_sim.coupling.deformable.{name}').OPERATOR
    assert declared.status == ns.ops.get(name).status == 'reference'
