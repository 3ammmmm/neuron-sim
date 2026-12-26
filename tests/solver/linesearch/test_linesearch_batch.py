# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
"""Evaluator observer (MuJoCo 4.1.0 PrimalSearch witnesses)."""

from unittest.mock import patch

import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.solver.linesearch.solver_linesearch import reference as solver
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


def search(smooth, dtype, budget):
    inputs = scalar_problem([-3] * len(smooth), smooth, dtype, iterations=budget, tolerance=0.02)
    return solver.linesearch_result(*inputs)


def capture(inputs):
    prepare = solver._prepare
    histories = [[] for _ in inputs[2].qacc]

    def recording(*args):
        evaluate, gauss = prepare(*args)

        def recorded(alpha, env=slice(None)):
            point = evaluate(alpha, env)
            for index, row in zip(np.arange(len(histories))[env], np.stack(point, axis=-1), strict=True):
                histories[index].append(row)
            return point

        return recorded, gauss

    with patch.object(solver, '_prepare', recording):
        result = solver.linesearch_result(*inputs)
    return [np.asarray(rows) for rows in histories], result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('smooth', [(1.984375, 0.8125), (0.8125, 1.984375)], ids=['early-first', 'early-last'])
def test_selected_record(smooth, dtype):
    singles = {}
    for target in smooth:
        _, previous_step, _ = search([target], dtype, 3)
        singles[target] = search([target], dtype, 4)
        refreshed, alpha, delta_cost = singles[target]
        early = target > 1
        endpoint = target - 1 if early else target / 2
        assert (previous_step.item() == alpha.item()) == early
        np.testing.assert_array_equal(alpha, np.array([endpoint + 3], dtype=dtype), strict=True)
        initial_cost = 0.5 * (-3 - target)**2 + 2.5
        final_cost = 0.5 * ((endpoint - target)**2 + endpoint**2)
        np.testing.assert_array_equal(delta_cost, np.array([final_cost - initial_cost], dtype=dtype), strict=True)
        assert_fields({'qacc': refreshed.qacc, 'efc_force': refreshed.efc_force},
                      {'qacc': [[endpoint]], 'efc_force': [[-endpoint]]}, 'solve_newton@training', dtype=dtype)

    probes, (refreshed, alpha, delta_cost) = capture(
        scalar_problem([-3] * len(smooth), smooth, dtype, iterations=4, tolerance=0.02))
    late = smooth.index(0.8125)
    assert len(probes[1 - late]) == 3 and len(probes[late]) == 4
    assert probes[late][-1, 0] == singles[smooth[late]][1].item()
    for index, target in enumerate(smooth):
        reference, step, change = singles[target]
        env = slice(index, index + 1)
        np.testing.assert_array_equal(alpha[env], step, strict=True, err_msg=f'alpha: {target=}')
        np.testing.assert_array_equal(delta_cost[env], change, strict=True, err_msg=f'delta_cost: {target=}')
        assert_fields({'qacc': refreshed.qacc[env], 'efc_force': refreshed.efc_force[env]},
                      {'qacc': reference.qacc, 'efc_force': reference.efc_force}, 'solve_newton@training', dtype=dtype)
