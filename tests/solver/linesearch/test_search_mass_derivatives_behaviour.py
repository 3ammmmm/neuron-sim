# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: second humanoid mass polynomial.
"""Check the isolated mass term after a nonzero finite-budget Newton update."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton_directions.newton_initial_limit_direction.reference import newton_initial_limit_direction
from neuron_sim.solver.linesearch.search_mass_delta import search_mass_delta
from neuron_sim.solver.linesearch.search_mass_derivatives import search_mass_derivatives
from neuron_sim.primitives.support.reference import full_m
from tests.solver.newton_directions.test_newton_initial_limit_direction_behaviour_3 import first_round as first_round
from tests.solver.newton_directions.test_newton_initial_limit_direction_behaviour_3 import system as system


@pytest.fixture
def budget():
    return 3


def _evaluate(mass, offset, search, alpha):
    delta = search_mass_delta(mass, offset, search, alpha)
    slope, curvature = search_mass_derivatives(mass, offset, search, alpha)
    for value in (delta, slope, curvature):
        assert value.shape == alpha.shape and value.dtype == alpha.dtype
    return delta, slope, curvature


def _check(actual, expected):
    testing.assert_fields({'solver_cost': actual}, {'solver_cost': np.array([expected])},
                          'solve_newton@training', 'humanoid', actual.dtype)


@pytest.mark.parametrize('step', [-0.5, 0.25, 1.0])
def test_second_mass_polynomial(system, first_round, step):
    from tests.support.mujoco_reference import metrics

    hessian, grad, _, _, first, _, endpoint = system
    mjm, source, qacc, active = endpoint
    search = newton_direction(hessian, grad)
    assert search.dtype == grad.dtype == qacc.dtype
    results = metrics.check_newton_direction(
        mjm, source, qacc, 'solve_newton@validation', metrics.Tolerances.load(), qacc.dtype.name,
        model='humanoid', search=search[0], grad=grad[0], state=np.where(active, 1, 0))
    assert all(result.ok for result in results), [result.line() for result in results]

    rows = first_round[0]
    model = loader.put_model(mjm).cast(qacc.dtype)
    mass = full_m(model, rows)
    offset = qacc[None] - rows.qacc_smooth
    alpha = np.array([step], dtype=qacc.dtype)
    raw = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, raw)
    direction = search[0].astype(np.float64)
    linear = direction @ raw @ (qacc.astype(np.float64) - rows.qacc_smooth[0])
    bend = direction @ raw @ direction
    expected = step * linear + 0.5 * step**2 * bend, linear + step * bend, bend
    actual = _evaluate(mass, offset, search, alpha)
    for value, reference in zip(actual, expected, strict=True):
        _check(value, reference)

    old_direction = _evaluate(mass, offset, first, alpha)
    with pytest.raises(AssertionError, match='^solver_cost: .* > '):
        _check(old_direction[2], bend)
    start = newton_initial_limit_direction(model, rows).qacc
    old_start = _evaluate(mass, start - rows.qacc_smooth, search, alpha)
    np.testing.assert_array_equal(old_start[2], actual[2])
    with pytest.raises(AssertionError, match='^solver_cost: .* > '):
        _check(old_start[1], expected[1])
    for stale in (old_direction, old_start):
        with pytest.raises(AssertionError, match='^solver_cost: .* > '):
            _check(stale[0], expected[0])
