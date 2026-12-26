# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py, src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: observe consecutive CG searches. compare second-round mass terms.
"""Compare the second CG search's mass polynomial to its dense reconstruction."""

from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.linesearch.solver_linesearch import reference as _solver_linesearch
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from neuron_sim.solver.linesearch.search_mass_delta import search_mass_delta
from neuron_sim.solver.linesearch.search_mass_derivatives import search_mass_derivatives
from neuron_sim.primitives.support.reference import full_m
from tests.solver.cg.test_solve_cg import _case, metrics


@pytest.fixture(scope='module', params=[np.float32, np.float64])
def second_round(request):
    dtype = request.param
    case = _case('boxstack', 1, 'training', 0)
    model = loader.put_model(case.mjm_e).cast(dtype)
    data = loader.put_data(case.mjm_e, case.inputs, model, dtype)
    mass = full_m(model, data)
    first = solve_cg.init(model, data)
    previous = first.search.copy()
    second = solve_cg.iteration(model, data, first)
    assert np.all(second.alpha > 0)
    inputs = dict(M=mass, search=second.search.copy(), Ma=second.Ma.copy(),
                  qfrc_smooth=data.qfrc_smooth.copy(), offset=second.qacc - data.qacc_smooth)
    prepare = _solver_linesearch._prepare
    trials, coefficients = [], []

    def observe(*args):
        evaluate, gauss = prepare(*args)
        coefficients.append(gauss.copy())

        def record(alpha, env=slice(None)):
            if isinstance(env, slice) and np.all(alpha != 0) and not any(np.array_equal(alpha, old) for old in trials):
                trials.append(alpha.copy())
            return evaluate(alpha, env)

        return record, gauss

    with patch.object(_solver_linesearch, '_prepare', observe):
        solve_cg.iteration(model, data, second)
    gauss, = coefficients
    assert len(trials) >= 2
    return inputs, previous, gauss, trials


def check_cost(actual, expected):
    testing.assert_fields({'solver_cost': actual}, {'solver_cost': expected},
                          'solve_newton@training', dtype=actual.dtype)


@pytest.mark.parametrize('trial', [0, 1])
@pytest.mark.parametrize('term', ['cost', 'formal', 'rebuilt'])
def test_second_direction_mass(second_round, trial, term):
    inputs, _, gauss, trials = second_round
    mass, offset, direction = inputs['M'], inputs['offset'], inputs['search']
    alpha = trials[trial]
    linear, quadratic = gauss[:, 1:].T
    if term == 'cost':
        actual = alpha * linear + alpha**2 * quadratic
        delta = search_mass_delta(mass, offset, direction, alpha)
        dense = (value.astype(np.float64) for value in (alpha, direction, mass, offset))
        expected = np.array([step * (search @ matrix @ bias) + 0.5 * step**2 * (search @ matrix @ search)
                             for step, search, matrix, bias in zip(*dense, strict=True)])
        assert actual.dtype == delta.dtype == alpha.dtype
        check_cost(delta, expected)
        check_cost(actual, expected)
        return
    if term == 'formal':
        curvature = 2 * quadratic
        slope = linear + alpha * curvature
    else:
        slope, curvature = search_mass_derivatives(mass, offset, direction, alpha)
    assert slope.shape == curvature.shape == alpha.shape
    assert slope.dtype == curvature.dtype == alpha.dtype == mass.dtype
    checks = metrics.check_line_derivatives(alpha, 'float32', slope=slope, curvature=curvature, mass=inputs)
    assert len(checks) == 2 and all(check.ok for check in checks), [check.line() for check in checks]


@pytest.mark.parametrize('trial', [0, 1])
def test_previous_direction_rejected(second_round, trial):
    inputs, previous, gauss, trials = second_round
    mass, offset, direction = inputs['M'], inputs['offset'], inputs['search']
    alpha = trials[trial]
    linear, quadratic = gauss[:, 1:].T
    stale = search_mass_delta(mass, offset, previous, alpha)
    actual = alpha * linear + alpha**2 * quadratic
    current = search_mass_delta(mass, offset, direction, alpha)
    assert np.all(np.abs(actual - stale) > np.abs(actual - current))
    slope, curvature = search_mass_derivatives(mass, offset, previous, alpha)
    assert np.all(linear + alpha * (2 * quadratic) != slope)
    assert np.all(2 * quadratic != curvature)
    checks = metrics.check_line_derivatives(alpha, 'float32', slope=slope, curvature=curvature, mass=inputs)
    assert len(checks) == 2 and not any(check.ok for check in checks), [check.line() for check in checks]
