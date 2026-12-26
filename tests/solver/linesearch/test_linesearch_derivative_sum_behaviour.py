# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: second PrimalSearch derivatives.
"""Check trial derivatives along the next Newton direction after an accepted humanoid step."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.linesearch.linesearch_derivative_sum.reference import linesearch_derivative_sum
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton_directions.newton_initial_limit_direction.reference import newton_initial_limit_direction
from neuron_sim.solver.linesearch.search_mass_derivatives import search_mass_derivatives
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.linesearch.solver_linesearch.reference import _prepare
from neuron_sim.primitives.support.reference import mul_m
from neuron_sim.solver.linesearch.trial_row_residual.reference import trial_row_residual
from neuron_sim.types import ConstraintType
from tests.solver.linesearch.test_linesearch_derivative_sum_behaviour_2 import _check
from tests.solver.newton_directions.test_newton_initial_limit_direction_behaviour_3 import first_round as first_round
from tests.solver.newton_directions.test_newton_initial_limit_direction_behaviour_3 import system as system

pytestmark = pytest.mark.parametrize('budget', [3])


@pytest.fixture
def candidate(first_round, system):
    from tests.support.mujoco_reference import metrics

    rows, _, slots, _ = first_round
    hessian, grad, _, _, _, _, endpoint = system
    mjm, source, qacc, active = endpoint
    direction = newton_direction(hessian, grad)
    assert direction.dtype == grad.dtype == qacc.dtype
    results = metrics.check_newton_direction(
        mjm, source, qacc, 'solve_newton@validation', metrics.Tolerances.load(), direction.dtype.name,
        model='humanoid', search=direction[0], grad=grad[0], state=np.where(active, 1, 0))
    assert all(result.ok for result in results), [result.line() for result in results]

    model = loader.put_model(mjm).cast(direction.dtype)
    ctx = replace(init_context(model, rows, qacc[None]), search=direction)
    mv = mul_m(model, rows, direction)
    jv = search_row_slope(rows.efc_J, rows.efc_active, direction)
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    offset = ctx.qacc.astype(np.float64) - rows.qacc_smooth
    jac = rows.efc_J[:, slots].astype(np.float64)
    start = jac @ qacc - rows.efc_aref[:, slots]
    rate = jac @ direction[0]
    weight = rows.efc_D[:, slots]
    kind = rows.efc_type[:, slots]
    assert np.all((kind == ConstraintType.LIMIT_JOINT) | (kind == ConstraintType.CONTACT_PYRAMIDAL))

    def score(step, stale=False):
        trial = ctx
        if stale:
            first = newton_initial_limit_direction(model, rows)
            trial = replace(ctx, Jaref=init_context(model, rows, first.qacc).Jaref)
        evaluate, _ = _prepare(model, rows, trial, mv, jv)
        point = evaluate(np.full_like(ctx.cost, step))
        assert point.deriv_0.dtype == point.deriv_1.dtype == direction.dtype
        alpha = np.array([step], dtype=np.float64)
        mass_terms = search_mass_derivatives(mass[None], offset, direction.astype(np.float64), alpha)
        residual = trial_row_residual(start, rate, alpha, rows.efc_active[:, slots])
        quadratic = residual < 0
        assert np.any(quadratic & (kind == ConstraintType.CONTACT_PYRAMIDAL))
        total = linesearch_derivative_sum(*mass_terms, weight * residual * rate, weight * rate**2, quadratic)
        return point, total

    return score


@pytest.mark.parametrize('step', [0.125, 0.3125, 0.5])
def test_second_trial_derivatives(candidate, step):
    point, (slope, curvature) = candidate(step)
    _check(point.deriv_0, slope)
    _check(point.deriv_1, curvature)


def test_rejects_first_residual(candidate):
    wrong, (slope, _) = candidate(0.3125, stale=True)
    with pytest.raises(AssertionError, match='solver_cost:'):
        _check(wrong.deriv_0, slope)
