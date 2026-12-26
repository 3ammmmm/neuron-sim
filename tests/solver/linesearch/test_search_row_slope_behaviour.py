# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: second Newton contact cost delta.
"""Check humanoid contact trials from the first accepted Newton point."""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton_directions.newton_initial_limit_direction.reference import newton_initial_limit_direction
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.linesearch.solver_linesearch.reference import _prepare
from tests.solver.linesearch.test_humanoid_newton_row_rate import first_round as first_round
from tests.solver.newton_directions.test_newton_initial_limit_direction_behaviour_2 import PYRAMID
from tests.solver.newton_directions.test_newton_initial_limit_direction_behaviour_3 import system as system

pytestmark = pytest.mark.parametrize('budget', [3])


@pytest.fixture
def second_trial(first_round, system):
    from tests.support.mujoco_reference import metrics

    rows, first, _, _ = first_round
    hessian, grad, _, _, _, _, endpoint = system
    mjm, source, qacc, active = endpoint
    dtype = first.dtype
    model = loader.put_model(mjm).cast(dtype)
    direction = newton_direction(hessian, grad)
    assert direction.dtype == qacc.dtype == dtype
    results = metrics.check_newton_direction(
        mjm, source, qacc, 'solve_newton@validation', metrics.Tolerances.load(), dtype.name,
        model='humanoid', search=direction[0], grad=grad[0], state=np.where(active, 1, 0))
    assert all(result.ok for result in results), [result.line() for result in results]

    mask = rows.efc_active & (rows.efc_type == PYRAMID)
    assert mask.any() and (rows.efc_active & ~mask).any()
    jac = rows.efc_J[mask].astype(np.float64)
    aref = rows.efc_aref[mask].astype(np.float64)
    weight = rows.efc_D[mask].astype(np.float64)
    start = qacc.astype(np.float64)
    search = direction[0].astype(np.float64)

    def cost(acceleration):
        residual = jac @ acceleration - aref
        return 0.5 * weight @ np.minimum(residual, 0.)**2

    def trial(alpha, stale=None):
        origin = newton_initial_limit_direction(model, rows).qacc if stale == 'start' else qacc[None]
        ctx = replace(init_context(model, rows, origin), search=first if stale == 'direction' else direction)
        jv = search_row_slope(rows.efc_J, rows.efc_active, ctx.search)
        contacts = rows.replace(efc_active=mask, qfrc_smooth=ctx.Ma)
        evaluate, _ = _prepare(model, contacts, ctx, np.zeros_like(ctx.search), jv)
        actual = evaluate(np.array([alpha], dtype=dtype)).cost
        expected = np.array([cost(start + alpha * search) - cost(start)])
        assert ctx.Jaref.dtype == jv.dtype == actual.dtype == dtype
        return actual, expected

    return trial


def _check(actual, expected):
    testing.assert_fields({'solver_cost': actual}, {'solver_cost': expected},
                          'solve_newton@training', 'humanoid', actual.dtype)


@pytest.mark.parametrize('alpha', [0., 0.25, 0.5, 1.])
def test_second_contact_cost(second_trial, alpha):
    actual, expected = second_trial(alpha)
    _check(actual, expected)
    if alpha:
        assert actual[0] != 0 and expected[0] != 0
    else:
        np.testing.assert_array_equal(actual, [0.])


@pytest.mark.parametrize('stale', ['direction', 'start'])
def test_rejects_first_round_reuse(second_trial, stale):
    actual, expected = second_trial(1.)
    _check(actual, expected)
    wrong, _ = second_trial(1., stale)
    assert np.isfinite(wrong).all()
    with pytest.raises(AssertionError, match='^solver_cost: .* > '):
        _check(wrong, expected)
