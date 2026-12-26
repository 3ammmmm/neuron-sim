"""Operators reached only through Options(variant=...) or Options(slider=...) never claim Trainium.

The coupling options refuse a variant and the slider on device "trainium" at attach, so the only public reach
of these operators runs on cpu and the simulator. Their status must not say "verified on Trainium".
"""

from importlib import import_module

import pytest

import neuron_sim as ns
from neuron_sim.coupling import solver
from neuron_sim.ops.operator import STATUS_DEVICES

OPTION_ONLY = tuple(sorted(name for name, row in solver.OPERATORS.items()
                           if row.mode == 'step' and row.option in ('variant', 'slider')))


def test_option_only_operators_are_listed():
    assert OPTION_ONLY == ('cable_rigid_slider', 'cloth_rigid_coupling', 'cloth_wet_anchor', 'fem_rigid_attachment',
                           'mpm_rigid_coupling', 'pbd_cable_anchor', 'pbd_cloth_anchor', 'sph_fem_wall')


@pytest.mark.parametrize('name', OPTION_ONLY)
def test_option_only_operator_is_not_chip(name):
    operator = ns.ops.get(name)
    assert operator.status != 'chip'
    assert 'trainium' not in STATUS_DEVICES[operator.status]


@pytest.mark.parametrize('name', OPTION_ONLY)
def test_declaration_matches_the_catalogue(name):
    operator = ns.ops.get(name)
    declared = import_module(operator.module).OPERATOR
    assert declared.status == operator.status
