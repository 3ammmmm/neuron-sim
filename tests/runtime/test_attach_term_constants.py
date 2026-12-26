"""Term constants are checked when the topic is attached, by the rules their operators state.

``attach.constant`` refuses a value of the wrong type, shape or range with a message that names the topic, the
term, the constant and, for a value given per environment, the row; ``attach.checks`` builds a topic's
``Solver.CONSTANT_CHECKS`` from a table, and constants left out are not checked.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cable import solver as cable
from neuron_sim.cloth import solver as cloth
from neuron_sim.errors import OptionsError
from neuron_sim.mpm import solver as mpm
from neuron_sim.pbd import solver as pbd
from neuron_sim.runtime import attach
from neuron_sim.sph import solver as sph

SIM = SimpleNamespace(_data=SimpleNamespace(nenv=3, dtype=np.float32), _model=SimpleNamespace(nbody=4))


def _constant(value, rule=None, **keywords):
    return attach.constant('fem', 'fem_term', 'alpha', value, rule, **keywords)


def test_a_good_value_comes_back_broadcast():
    value = _constant([1.0, 2.0], attach.FINITE_NONNEGATIVE, shape=(3, 2), env=True)
    assert value.shape == (3, 2) and value.dtype == np.float64
    assert _constant(np.int32(2), integer=True).dtype == np.int32


@pytest.mark.parametrize('value, match', [
    (None, 'expected real numbers, got None'),
    ('wide', "expected real numbers, got 'wide'"),
    ([[1.0], [1.0, 2.0]], '(expected an array|expected real numbers)'),
])
def test_values_that_are_not_numbers_are_refused_by_name(value, match):
    with pytest.raises(OptionsError, match=rf'^fem Options\.terms: fem_term alpha: {match}'):
        _constant(value)


def test_a_float_table_is_refused_where_integers_are_expected():
    with pytest.raises(OptionsError, match=r'fem_term alpha: expected integers, got shape \(2,\) \(float64\)'):
        _constant(np.array([0.0, np.nan]), integer=True)


def test_axes_and_width_are_checked():
    with pytest.raises(OptionsError, match=r'expected integers with 2 axes and 3 entries on the last axis, got '
                                           r'shape \(3,\)'):
        _constant(np.arange(3), integer=True, ndim=2, width=3)
    with pytest.raises(OptionsError, match=r'with 1 or 2 axes, got shape \(\)'):
        _constant(np.int64(3), integer=True, ndim=(1, 2))


def test_a_value_of_the_wrong_shape_names_the_shape():
    with pytest.raises(OptionsError, match=r'fem_term alpha: expected a value broadcastable to \(3, 2\), got shape '
                                           r'\(3,\)'):
        _constant(np.ones(3), shape=(3, 2))


def test_a_bad_entry_names_its_row():
    value = np.ones((3, 2))
    value[2, 1] = np.nan
    with pytest.raises(OptionsError, match=r'expected finite values >= 0; row 2 entry \(1,\) is nan'):
        _constant(value, attach.FINITE_NONNEGATIVE, shape=(3, 2), env=True)
    with pytest.raises(OptionsError, match=r'expected finite values >= 0; entry \(1,\) is -1.0'):
        _constant([0.0, -1.0], attach.FINITE_NONNEGATIVE, shape=(3, 2), env=True)
    with pytest.raises(OptionsError, match=r'expected values in \[0, 1\], got 1.5'):
        _constant(1.5, attach.UNIT_INTERVAL)


def test_the_mask_limits_the_rule_to_the_entries_the_operator_checks():
    valid = np.array([[True, True], [True, False], [True, True]])
    value = np.ones((3, 2))
    value[1, 1] = np.nan
    _constant(value, attach.FINITE_NONNEGATIVE, shape=(3, 2), env=True, where=valid)
    valid[1, 1] = True
    with pytest.raises(OptionsError, match='row 1'):
        _constant(value, attach.FINITE_NONNEGATIVE, shape=(3, 2), env=True, where=valid)


def test_a_rule_that_only_compares_lets_nan_through():
    _constant(np.nan, attach.NONNEGATIVE)
    with pytest.raises(OptionsError, match='expected values >= 0, got -0.5'):
        _constant(-0.5, attach.NONNEGATIVE)


@pytest.mark.parametrize('value', [-1, 1.5, True, None, '3'])
def test_a_count_is_a_nonnegative_integer(value):
    with pytest.raises(OptionsError, match=r'^pbd Options\.terms: pbd_term iterations: expected an integer >= 0'):
        attach.count('pbd', 'pbd_term', 'iterations', value)
    assert attach.count('pbd', 'pbd_term', 'iterations', np.int64(4)) == 4


def test_checks_skip_constants_left_out_and_read_a_named_mask():
    check = attach.checks('pbd', {'pbd_term': {'iterations': ('count', {}),
                                               'stretch': (attach.FINITE_NONNEGATIVE, {'where': 'valid'})}})
    check['pbd_term'](SIM, None, {})
    check['pbd_term'](SIM, None, dict(stretch=np.array([1.0, np.nan]), valid=np.array([True, False])))
    with pytest.raises(OptionsError, match=r'pbd Options\.terms: pbd_term stretch: .*entry \(1,\) is nan'):
        check['pbd_term'](SIM, None, dict(stretch=np.array([1.0, np.nan])))


def test_the_base_solver_checks_nothing_without_a_table():
    attach.Solver(SIM, None).check_constants('any_term', dict(alpha=np.nan))


@pytest.mark.parametrize('solver, term, constants, match', [
    (cable.Solver, 'cable_drag', dict(axial_drag=-1.0), 'cable Options.terms: cable_drag axial_drag'),
    (cable.Solver, 'cable_buoyancy', dict(gravity=(0, 0, np.nan)), 'cable Options.terms: cable_buoyancy gravity'),
    (cable.Solver, 'cable_heat', dict(heat_capacity=-2.0), 'cable Options.terms: cable_heat heat_capacity'),
    (cloth.Solver, 'cloth_mass_load', dict(density=-1.0), 'cloth Options.terms: cloth_mass_load density'),
    (cloth.Solver, 'cloth_membrane_damping', dict(shear=np.inf), 'cloth Options.terms: cloth_membrane_damping shear'),
    (cloth.Solver, 'cloth_strain_limit', dict(iterations=-1), 'cloth Options.terms: cloth_strain_limit iterations'),
    (cloth.Solver, 'cloth_strain_limit', dict(lower=1.25, upper=1.0, iterations=2),
     'cloth_strain_limit lower: expected lower <= upper'),
    (sph.Solver, 'sph_surface_tension', dict(surface_tension=np.array([.5, .5])),
     'sph Options.terms: sph_surface_tension surface_tension: expected real numbers with 0 axes'),
    (sph.Solver, 'sph_vorticity', dict(epsilon=-0.1), 'sph Options.terms: sph_vorticity epsilon'),
    (mpm.Solver, 'mpm_heat_transfer', dict(conductance=np.nan), 'mpm Options.terms: mpm_heat_transfer conductance'),
    (pbd.Solver, 'pbd_dihedral', dict(iterations=2.0), 'pbd Options.terms: pbd_dihedral iterations'),
    (pbd.Solver, 'pbd_shape_matching', dict(iterations=True), 'pbd Options.terms: pbd_shape_matching iterations'),
    (pbd.Solver, 'pbd_strain_limit', dict(stretch=np.array([[0.1, np.nan]]), constraint_valid=np.ones((1, 2), bool)),
     'pbd Options.terms: pbd_strain_limit stretch'),
])
def test_topic_tables_refuse_what_their_operators_refuse(solver, term, constants, match):
    with pytest.raises(OptionsError, match=match):
        solver.CONSTANT_CHECKS[term](SIM, None, constants)


@pytest.mark.parametrize('solver, term, constants', [
    (cable.Solver, 'cable_drag', dict(flow=(1, 0, 0), axial_drag=0.5, transverse_drag=2.0)),
    (cloth.Solver, 'cloth_strain_limit', dict(lower=.875, upper=1., iterations=4)),
    (cloth.Solver, 'cloth_mass_load', dict(density=np.nan)),
    (sph.Solver, 'sph_surface_tension', dict(surface_tension=.5)),
    (mpm.Solver, 'mpm_heat_transfer', dict(conductance=(0.5, 0.5, 0.0))),
    (pbd.Solver, 'pbd_strain_limit', dict(stretch=np.array([[0.1, np.nan]]),
                                          constraint_valid=np.array([[True, False]]), iterations=3)),
])
def test_topic_tables_take_what_their_operators_take(solver, term, constants):
    solver.CONSTANT_CHECKS[term](SIM, None, constants)


def test_every_checked_term_is_a_term_of_its_topic():
    for solver in (cable.Solver, cloth.Solver, sph.Solver, mpm.Solver, pbd.Solver):
        for term in solver.CONSTANT_CHECKS:
            assert solver.OPERATORS[term].mode in attach.TERMS, term
