# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: per-environment scalar reference.
"""One Hager-Zhang direction update, after the new gradient is available."""

from typing import NamedTuple

import mujoco
import numpy as np
import pytest


class DirectionInputs(NamedTuple):
    search: np.ndarray
    grad: np.ndarray
    gradold: np.ndarray
    Mgrad: np.ndarray
    Mgradold: np.ndarray


_ROWS = {
    'restart': ((2, 0), (1, 2), (2, 1), (1, 2), (2, 1)),
    'orthogonal': ((2, 0), (1, 2), (1, 1), (1, 2), (1, 1)),
    'ordinary': ((2, 0), (-1, 2), (-2, 1), (-2, 2), (-4, 1)),
    'bound': ((2, 0), (64, 0), (63, -1), (64, 0), (63, -1)),
    'small_grad': ((0, 2), (0, 1/128), (-1, 1/128-1), (0, 65536), (-2**23, 65536-2**23)),
    'cancellation': ((4097, 4096), (4097, -4098), (0, 0), (1, 0), (1, 0)),
}


def direction_cases(names=('restart', 'ordinary', 'bound'), dtype=np.float64):
    """Return fresh (nenv, nv) inputs in the requested environment order."""
    columns = zip(*(_ROWS[name] for name in names), strict=True)
    return DirectionInputs(*(np.array(column, dtype=dtype) for column in columns))


def _dot(left, right):
    total = left.dtype.type(0)
    for first, second in zip(left, right, strict=True):
        total += first * second
    return total


def reference_direction(inputs):
    """Return (dy, beta, next search) in input precision, in C expression order."""
    scalar = inputs.search.dtype.type
    minval = scalar(mujoco.mjMINVAL)
    dy = np.empty(len(inputs.search), dtype=scalar)
    beta = np.empty_like(dy)
    direction = np.empty_like(inputs.search)
    for env, row in enumerate(zip(*inputs, strict=True)):
        search, grad, gradold, Mgrad, Mgradold = row
        graddif = grad - gradold
        Mgraddif = Mgrad - Mgradold
        dy[env] = _dot(search, graddif)
        if dy[env] < minval:
            beta[env] = 0
        else:
            y_dot_My = _dot(graddif, Mgraddif)
            y_dot_Mgrad = _dot(graddif, Mgrad)
            d_dot_grad = _dot(search, grad)
            beta_hz = (y_dot_Mgrad - scalar(2) * (y_dot_My / dy[env]) * d_dot_grad) / dy[env]
            denominator = np.sqrt(_dot(search, search)) * min(scalar(0.01), np.sqrt(_dot(grad, grad)))
            beta[env] = max(scalar(-1) / max(minval, denominator), beta_hz)
        direction[env] = -Mgrad + beta[env] * search
    return dy, beta, direction


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('name', 'dy', 'beta', 'direction'), [
    ('restart', -2, 0, (-1, -2)),
    ('orthogonal', 0, 0, (-1, -2)),
    ('ordinary', 2, 3, (8, -2)),
    ('bound', 2, -50, (-164, 0)),
    ('small_grad', 2, -64, (0, -65664)),
])
def test_hand_computed(name, dy, beta, direction, dtype):
    actual_dy, actual_beta, actual_direction = reference_direction(direction_cases([name], dtype))
    assert actual_dy.dtype == actual_beta.dtype == actual_direction.dtype == dtype
    np.testing.assert_array_equal(actual_dy, [dy])
    np.testing.assert_array_equal(actual_beta, [beta])
    np.testing.assert_array_equal(actual_direction, [direction])


@pytest.mark.parametrize(('dtype', 'dy', 'beta', 'direction'), [
    (np.float32, 0, 0, (-1, 0)),
    (np.float64, 1, 4097, (4097**2 - 1, 4097*4096)),
])
def test_dot_cancellation(dtype, dy, beta, direction):
    """4097² rounds to 4096×4098 in float32; in float64 it exceeds it by one."""
    actual_dy, actual_beta, actual_direction = reference_direction(direction_cases(['cancellation'], dtype))
    np.testing.assert_array_equal(actual_dy, [dy])
    np.testing.assert_array_equal(actual_beta, [beta])
    np.testing.assert_array_equal(actual_direction, [direction])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_branches(dtype):
    dy, beta, direction = reference_direction(direction_cases(dtype=dtype))
    np.testing.assert_array_equal(direction, [[-1, -2], [8, -2], [-164, 0]])
    np.testing.assert_array_equal(dy, [-2, 2, 2])
    np.testing.assert_array_equal(beta, [0, 3, -50])
