# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
"""Evaluator observer for the batched line search (MuJoCo 4.1.0 PrimalSearch witnesses)."""

import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_ls_budget_exit_index import witness
from tests.solver.linesearch.test_linesearch_batch import capture
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


def observe(smooth, rounds):
    inputs = scalar_problem([-3] * len(smooth), smooth, np.float32, iterations=rounds + 2, tolerance=0.02)
    histories, result = capture(inputs)
    width = 2 + 3 * rounds
    records = np.zeros((len(smooth), width, 4), np.float32)
    done = np.ones((len(smooth), width), np.int32)
    for env, rows in enumerate(histories):
        records[env, :len(rows)] = rows
        done[env, :len(rows)] = 0
    return (*np.moveaxis(records[..., :3], -1, 0), done), result


def single(target, rounds):
    (steps, costs, _, done), (ctx, step, cost) = observe([target], rounds)
    matches, = np.nonzero((steps[0] == step.item()) & (costs[0] == cost.item()) & ~done[0].astype(bool))
    index, = matches
    return index, step.item(), cost.item(), ctx.qacc.item(), np.count_nonzero(done == 0)


def launch(columns, rounds, level, tmp_path):
    from neuron_sim.solver.linesearch import budget_batch_exit as exit_kernel
    from tests.support import kernel_contract_checks as _testing

    count = len(columns[-1])
    model, _, _ = scalar_problem([-3], [1], np.float32, iterations=rounds)
    group = (count + 127) // 128
    kernel = exit_kernel.build(model, group)
    lanes = np.arange(128 * group) % count
    args = tuple(np.asarray(data, dtype)[lanes].reshape(shape) for data, dtype, shape in
                 zip(columns, kernel.dtypes, kernel.shapes, strict=True))
    if level == 'nki':
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        outputs, _, _ = compile_program(kernel, args, tmp_path)
    for out in outputs:
        assert out.shape == (128, group, 1, 1)
    return tuple(out.reshape(-1)[:count] for out in outputs)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count,reverse,rounds', [(1, False, 2), (7, False, 1), (7, False, 2), (7, True, 2),
                                                 (129, True, 2)])
def test_batch_exit(count, reverse, rounds, level, tmp_path):
    early, late = 1.984375, 0.8125
    cases = [(early, rounds), (late, rounds), (late, 1)]
    rows = [cases[index % len(cases)] for index in range(count)]
    if reverse:
        for first in range(0, count - 1, len(cases)):
            rows[first], rows[first + 1] = rows[first + 1], rows[first]
    singles = {case: single(*case) for case in set(rows)}
    targets = [target for target, _ in rows]
    operands, _ = observe(targets, rounds)
    indices, steps, costs, endpoints, budgets = map(np.array, zip(*(singles[row] for row in rows), strict=True))
    if count > 1 and rounds == 2:
        assert np.array_equal(operands[3][:, 3], np.array(targets) == early)
        assert singles[late, 1][0] != singles[late, 2][0]
        assert not np.any(indices == operands[0].shape[1] - 1)

    outputs = launch((*operands, budgets), rounds, level, tmp_path)
    for output, expected, dtype in zip(outputs, (indices, steps, costs), (np.int32, np.float32, np.float32),
                                       strict=True):
        np.testing.assert_array_equal(output, expected.astype(dtype), strict=True)
    assert_fields({'qacc': -3 + outputs[1]}, {'qacc': endpoints}, 'solve_newton@training', dtype=np.float32)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_rejected_prefix(level, tmp_path):
    rejected, secant = witness(2, False), witness(3, False)
    assert rejected.points == secant.points[:2]
    budgets = [0, 2, 3, 5]
    columns = tuple(np.tile([getattr(point, field) for point in secant.points] + [tail] * 2, (4, 1))
                    for field, tail in [('alpha', 8.), ('delta', -8.), ('slope', 0.)])
    done = np.zeros((4, 5), np.int32)
    done[-1, 2] = 1
    outputs = launch((*columns, done, budgets), 1, level, tmp_path)
    for output, expected, dtype in zip(outputs, ((rejected.selected, secant.selected),
                                                 (0., secant.points[secant.selected].alpha),
                                                 (0., secant.points[secant.selected].delta)),
                                       (np.int32, np.float32, np.float32), strict=True):
        reject, accept = expected
        np.testing.assert_array_equal(output, np.array([reject, reject, accept, reject], dtype), strict=True)
    for lane, case in ((1, rejected), (2, secant)):
        qacc = np.float32(case.start) + outputs[1][lane:lane + 1] * np.float32(case.direction)
        assert_fields({'qacc': qacc, 'solver_cost': -outputs[2][lane]},
                      {'qacc': case.solved.qacc, 'solver_cost': case.solved.solver[0].improvement},
                      'solve_newton@training', dtype=np.float32)
