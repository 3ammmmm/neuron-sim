from dataclasses import fields

import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from tests.solver.linesearch.test_linesearch_batch import capture
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


def run_trace(smooth, dtype):
    trace = []
    for budget in (2, 3, 4):
        problem = scalar_problem([-3] * len(smooth), smooth, dtype, iterations=budget, tolerance=0.02)
        histories, result = capture(problem)
        final = np.stack([rows[-1] for rows in histories])
        done = np.abs(final[:, 2]) < problem[0].opt.tolerance
        lo, hi = (np.stack([rows[index] for rows in histories]) for index in (0, 1))
        lo = np.where((done | (final[:, 2] < 0))[:, None], final, lo)
        hi = np.where((done | (final[:, 2] > 0))[:, None], final, hi)
        trace.append((done, lo, hi))
    return trace, result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('smooth', [(1.984375, 0.8125), (0.8125, 1.984375)], ids=['early-first', 'early-last'])
def test_frozen_interval(smooth, dtype):
    """C'(q) = q - target + clip(q, -1, 1); the curvature inside the bend is two."""
    trace, (ctx, alpha, delta) = run_trace(smooth, dtype)
    for index, target in enumerate(smooth):
        solo, (reference, step, change) = run_trace([target], dtype)
        early = target > 1
        start, trial, candidate, optimum = -3, target + 1, target - 1, target / 2
        assert (abs(2 * candidate - target) < 0.02) == early
        if early:
            assert optimum != candidate
            for frozen, later in zip(solo[1][1:], solo[2][1:], strict=True):
                np.testing.assert_array_equal(later, frozen, strict=True)
        final = candidate if early else optimum
        brackets = [(start, trial), (candidate, candidate if early else trial), (final, final)]
        for batch_round, solo_round, done, bracket in zip(trace, solo, [False, early, True], brackets, strict=True):
            np.testing.assert_array_equal(solo_round[0], [done])
            for endpoint, position in zip(solo_round[1:], bracket, strict=True):
                np.testing.assert_array_equal(endpoint[:, 0], [position - start])
            for actual, expected in zip(batch_round, solo_round, strict=True):
                np.testing.assert_array_equal(actual[index:index + 1], expected, strict=True)
        np.testing.assert_array_equal(alpha[index:index + 1], step, strict=True)
        np.testing.assert_array_equal(delta[index:index + 1], change, strict=True)
        assert_fields({'qacc': reference.qacc}, {'qacc': [[final]]}, 'solve_newton@training', dtype=dtype)
        assert_fields({'qacc': ctx.qacc[index:index + 1]}, {'qacc': reference.qacc},
                      'solve_newton@training', dtype=dtype)
        for field in fields(ctx):
            if field.name != 'qacc':
                np.testing.assert_array_equal(getattr(ctx, field.name)[index:index + 1], getattr(reference, field.name),
                                              strict=True, err_msg=field.name)
