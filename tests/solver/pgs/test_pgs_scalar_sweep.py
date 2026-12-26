"""Hand solutions and an independent scalar PGS recurrence."""

import numpy as np
import pytest

from tests.support import fixtures as testing
from tests.support.solver.pgs_scalar_sweep import pgs_scalar_sweep

pytestmark = pytest.mark.parametrize('dtype', [np.float64, np.float32])


def _gradient(coefficients, values, rows, rhs):
    return sum(coefficients[col] * values[col] for col in rows) - rhs


def _reference(matrix, rhs, initial, active, unilateral, iterations):
    matrix, rhs, initial = (array.astype(np.float64) for array in (matrix, rhs, initial))
    force = np.zeros_like(initial)
    residual = np.zeros_like(initial)
    for env in range(len(rhs)):
        rows = np.flatnonzero(active[env])
        values = force[env]
        values[rows] = initial[env, rows]

        for _ in range(iterations):
            for row in rows:
                gradient = _gradient(matrix[env, row], values, rows, rhs[env, row])
                values[row] -= gradient / matrix[env, row, row]
                if unilateral[env, row] and values[row] < 0:
                    values[row] = 0
        for row in rows:
            residual[env, row] = _gradient(matrix[env, row], values, rows, rhs[env, row])
    return force, residual


def _check(inputs, iterations, expected):
    dtype = inputs[0].dtype
    initial = inputs[2].copy()
    force, residual = pgs_scalar_sweep(*inputs, iterations)
    np.testing.assert_array_equal(inputs[2], initial)
    reference = {'efc_force': np.asarray(expected[0], np.float64)}
    testing.assert_fields({'efc_force': force}, reference, 'solve_cg@training', dtype=dtype)
    assert residual.dtype == dtype
    np.testing.assert_array_equal(residual, expected[1])
    np.testing.assert_array_equal(force[~inputs[3]], 0)
    return force, residual


@pytest.mark.parametrize('rhs, unilateral, force, residual', [
    (-6, False, -3, 0),
    (-6, True, 0, 6),
    (6, True, 3, 0),
    (0, True, 0, 0),
])
def test_single_row(dtype, rhs, unilateral, force, residual):
    inputs = (np.array([[[2]]], dtype), np.array([[rhs]], dtype), np.array([[5]], dtype),
              np.array([[True]]), np.array([[unilateral]]))
    _check(inputs, 1, ([[force]], [[residual]]))


@pytest.mark.parametrize('iterations, force, residual', [
    (0, [3, 2], [6, 3]),
    (1, [0, 2], [0, 0]),
])
def test_warm_start(dtype, iterations, force, residual):
    inputs = (np.array([[[2, 1], [1, 2]]], dtype), np.array([[2, 4]], dtype),
              np.array([[3, 2]], dtype), np.array([[True, True]]), np.array([[False, True]]))
    _check(inputs, iterations, ([force], [residual]))


@pytest.mark.parametrize('iterations, force, residual', [
    (1, [1, 1.5], [1.5, 0]),
    (2, [0.25, 1.875], [0.375, 0]),
    (3, [0.0625, 1.96875], [0.09375, 0]),
])
def test_sequential_budget(dtype, iterations, force, residual):
    """Synchronous round one gives [1, 2]; the exact solve gives [0, 2]."""
    inputs = (np.array([[[2, 1], [1, 2]]], dtype), np.array([[2, 4]], dtype),
              np.zeros((1, 2), dtype), np.array([[True, True]]), np.array([[False, True]]))
    _check(inputs, iterations, ([force], [residual]))


def test_projection_precedes_next_row(dtype):
    inputs = (np.array([[[2, 1], [1, 2]]], dtype), np.array([[-4, -2]], dtype),
              np.array([[2, 1]], dtype), np.array([[True, True]]), np.array([[True, False]]))
    _check(inputs, 1, ([[0, -1]], [[3, 0]]))


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 2])
def test_mixed_batch_and_tail(dtype, nenv, iterations):
    env = np.arange(nenv)
    matrix = np.tile(np.array([[2, 0.5, -0.5], [0.5, 4, 0.5], [-0.5, 0.5, 2]], dtype), (nenv, 1, 1))
    matrix[:, 0, 2] = matrix[:, 2, 0] = np.where(env % 2, 0.5, -0.5)
    rhs = np.column_stack((env % 7 - 3, env % 5 - 2, env % 9 - 4)).astype(dtype)
    initial = np.tile(np.array([1, 3, -2], dtype), (nenv, 1))
    active = np.column_stack((env % 4 != 3, env % 4 < 2, env % 4 != 3))
    unilateral = np.column_stack((env % 2 == 0, env % 3 == 0, env % 2 == 1))
    matrix[~active] = np.nan
    matrix.swapaxes(1, 2)[~active] = np.nan
    rhs[~active] = np.nan
    inputs = matrix, rhs, initial, active, unilateral
    before = _check(inputs, iterations, _reference(*inputs, iterations))
    rhs[-1, 0] += 8
    initial[-1, 2] += 4
    after = _check(inputs, iterations, _reference(*inputs, iterations))
    for original, changed in zip(before, after, strict=True):
        np.testing.assert_array_equal(original[:-1], changed[:-1])
    assert not np.array_equal(before[0][-1], after[0][-1])


def test_rounded_inputs(dtype):
    inputs = (np.array([[[2]]], dtype), np.array([[0.7]], dtype), np.array([[0.1]], dtype),
              np.array([[True]]), np.array([[True]]))
    _check(inputs, 1, _reference(*inputs, 1))


def test_no_rows(dtype):
    inputs = (np.empty((7, 0, 0), dtype), np.empty((7, 0), dtype), np.empty((7, 0), dtype),
              np.empty((7, 0), bool), np.empty((7, 0), bool))
    _check(inputs, 2, _reference(*inputs, 2))
