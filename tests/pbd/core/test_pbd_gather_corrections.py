"""Level-0 checks for particle ownership, sums and contribution counts.
"""

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_distance.reference import pbd_distance
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_gather_corrections

pytestmark = pytest.mark.parametrize('dtype', [np.float64, np.float32])


def _enumerate(endpoints, invmass, first, second, solvable):
    total = np.zeros((*invmass.shape, 3), dtype=invmass.dtype)
    count = np.zeros(invmass.shape, dtype=np.int32)
    for env, particle in np.ndindex(invmass.shape):
        if invmass[env, particle] == 0:
            continue
        for slot, (start, end) in enumerate(endpoints):
            if not solvable[env, slot]:
                continue
            if particle == start:
                total[env, particle] += first[env, slot]
                count[env, particle] += 1
            if particle == end:
                total[env, particle] += second[env, slot]
                count[env, particle] += 1
    return total, count


def _check(actual, expected):
    for value, reference in zip(actual, expected, strict=True):
        assert np.isfinite(value).all()
        np.testing.assert_array_equal(value, reference, strict=True)


@pytest.mark.parametrize('reverse', [False, True])
def test_chain_cancellation(dtype, reverse):
    pairs = np.array([[4, 0], [0, 2], [2, 1]])
    if reverse:
        pairs = pairs[:, ::-1]
    xpos = np.zeros((1, 6, 3), dtype)
    xpos[0, :, 0] = [4, 14, 8, 20, 0, 25]
    invmass = np.array([[1, 3, 1, 1, 1, 1]], dtype)
    valid = np.ones((1, 3), bool)
    projected = pbd_distance(pairs, xpos, invmass, np.full((1, 3), 2, dtype), valid)
    np.testing.assert_array_equal(projected[2], valid, strict=True)
    total = np.zeros_like(xpos)
    total[0, :, 0] = [0, -3, 0, 0, 1, 0]
    count = np.array([[2, 1, 2, 0, 1, 0]], np.int32)
    _check(pbd_gather_corrections(pairs, invmass, *projected), (total, count))


@pytest.mark.parametrize('fixed', [False, True])
def test_star(dtype, fixed):
    pairs = np.array([[3, 0], [1, 3], [3, 2], [3, 4]])
    xpos = np.array([[[4, 0, 0], [0, 6, 0], [0, 0, -8], [0, 0, 0], [-2, 0, 0]]], dtype)
    invmass = np.ones((1, 5), dtype)
    invmass[0, 3] = 0 if fixed else 1
    valid = np.ones((1, 4), bool)
    projected = pbd_distance(pairs, xpos, invmass, np.full((1, 4), 2, dtype), valid)
    np.testing.assert_array_equal(projected[2], valid, strict=True)
    total = np.array([[[-1, 0, 0], [0, -2, 0], [0, 0, 3], [1, 2, -3], [0, 0, 0]]], dtype)
    count = np.array([[1, 1, 1, 4, 1]], np.int32)
    if fixed:
        total *= 2
        total[0, 3] = 0
        count[0, 3] = 0
    _check(pbd_gather_corrections(pairs, invmass, *projected), (total, count))


def test_masked_slots(dtype):
    pairs = np.array([[0, 1], [1, 2], [2, 0]])
    invmass = np.array([[0, 1, 2]], dtype)
    first = np.array([[[9, 9, 9], [8, 8, 8], [1, 2, 3]]], dtype)
    second = np.array([[[4, 5, 6], [7, 7, 7], [9, 9, 9]]], dtype)
    solvable = np.array([[True, False, True]])
    expected = np.array([[[0, 0, 0], [4, 5, 6], [1, 2, 3]]], dtype), np.array([[0, 1, 1]], np.int32)
    _check(pbd_gather_corrections(pairs, invmass, first, second, solvable), expected)


def test_empty_constraints(dtype):
    pairs = np.empty((0, 2), np.int32)
    xpos = np.ones((7, 4, 3), dtype)
    invmass = np.ones((7, 4), dtype)
    projected = pbd_distance(pairs, xpos, invmass, np.empty((7, 0), dtype), np.empty((7, 0), bool))
    _check(pbd_gather_corrections(pairs, invmass, *projected), (np.zeros_like(xpos), np.zeros((7, 4), np.int32)))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_environments(dtype, nenv):
    rng = np.random.default_rng(1004)
    pairs = np.array([[5, 1], [2, 5], [5, 3], [1, 5], [0, 4], [2, 6], [0, 3]], np.int32)
    xpos = rng.normal(size=(nenv, 8, 3)).astype(dtype)
    xpos[:, 6] = xpos[:, 2]
    invmass = rng.uniform(1, 4, size=(nenv, 8)).astype(dtype)
    invmass[:, [0, 4]] = 0
    invmass[1::2, 3] = 0
    rest = rng.uniform(size=(nenv, len(pairs))).astype(dtype)
    valid = np.ones_like(rest, bool)
    valid[::2, 3] = False

    def run(order):
        weights = invmass[order]
        projected = pbd_distance(pairs, xpos[order], weights, rest[order], valid[order])
        solvable = valid[order].copy()
        solvable[:, 4:6] = False
        solvable[:, 6] = weights[:, 3] > 0
        np.testing.assert_array_equal(projected[2], solvable, strict=True)
        inputs = pairs, weights, *projected
        for array in inputs:
            array.flags.writeable = False
        result = pbd_gather_corrections(*inputs)
        _check(result, _enumerate(*inputs))
        return result

    baseline = run(slice(None))
    valid[-1, 0] = False
    changed = run(slice(None))
    _check(tuple(field[:-1] for field in changed), tuple(field[:-1] for field in baseline))
    np.testing.assert_array_equal(baseline[1][-1] - changed[1][-1], [0, 1, 0, 0, 0, 1, 0, 0])
    assert np.any(changed[0][-1] != baseline[0][-1])
    order = rng.permutation(nenv)
    _check(run(order), tuple(field[order] for field in changed))
