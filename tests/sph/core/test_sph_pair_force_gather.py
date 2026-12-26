"""Closed-form and per-particle checks for gathering SPH pair forces onto particles.
"""

import numpy as np
import pytest

from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather

pytestmark = pytest.mark.parametrize('dtype', [np.float64, np.float32])


@pytest.mark.parametrize(
    'pair, force_i, expected, count',
    [
        pytest.param([[1, 0]], [[2, -3, 0.5]], [[-2, 3, -0.5], [2, -3, 0.5]], [1, 1], id='two'),
        pytest.param(
            [[0, 1], [1, 2]], [[3, 1, -2], [1, -4, 2]],
            [[3, 1, -2], [-2, -5, 4], [-1, 4, -2]], [1, 2, 1], id='chain',
        ),
        pytest.param(
            [[0, 2], [2, 1], [3, 2]], [[1, 2, 0], [1, 3, 4], [0, 1, 4]],
            [[1, 2, 0], [-1, -3, -4], [0, 0, 0], [0, 1, 4], [0, 0, 0]],
            [1, 1, 3, 1, 0], id='star-cancellation-and-isolate',
        ),
        pytest.param(
            [[0, 1], [0, 1], [1, 0]], [[1, 0, 2], [0, 3, 0], [0, 0, 0]],
            [[1, 3, 2], [-1, -3, -2]], [3, 3], id='repeated-and-zero',
        ),
    ],
)
def test_closed_form(dtype, pair, force_i, expected, count):
    valid = np.ones((1, len(pair)), bool)
    for direction in (1, -1):
        force, actual_count = sph_pair_force_gather(
            np.array([pair])[:, :, ::direction], direction * np.array([force_i], dtype), valid, len(count)
        )
        np.testing.assert_array_equal(force, np.array([expected], dtype), strict=True)
        np.testing.assert_array_equal(actual_count, np.array([count], np.int32), strict=True)
        np.testing.assert_array_equal(force.sum(axis=1), np.zeros((1, 3), dtype), strict=True)


def check_by_particle(pair, force_i, valid, nparticle):
    nenv, nslot = valid.shape
    expected = np.zeros((nenv, nparticle, 3), force_i.dtype)
    count = np.zeros((nenv, nparticle), np.int32)
    for env, particle in np.ndindex(count.shape):
        for slot in range(nslot):
            if not valid[env, slot] or particle not in pair[env, slot]:
                continue
            count[env, particle] += 1
            sign = 1 if particle == pair[env, slot, 0] else -1
            for axis in range(3):
                expected[env, particle, axis] += sign * force_i[env, slot, axis]

    force, actual_count = sph_pair_force_gather(pair, force_i, valid, nparticle)
    np.testing.assert_array_equal(force, expected, strict=True)
    np.testing.assert_array_equal(actual_count, count, strict=True)
    np.testing.assert_array_equal(force.sum(axis=1), np.zeros((nenv, 3), force_i.dtype), strict=True)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frames(dtype, nenv):
    env = np.arange(nenv)[::-1, None]
    slot = np.arange(5)
    star = np.array([[0, 1], [2, 0], [0, 3], [4, 0], [0, 5]], np.int32)
    pair = (star + env[..., None]) % 7
    scale = (env + 1) * (slot + 1)
    force_i = np.stack((scale, slot - scale, scale + env), axis=-1).astype(dtype) / 8
    valid = np.ones(scale.shape, bool)
    check_by_particle(pair, force_i, valid, 7)
    valid[(env + slot) % 2 == 0] = False
    check_by_particle(pair, force_i, valid, 7)
    valid[:] = False
    check_by_particle(pair, force_i, valid, 7)


def test_padding(dtype):
    pair = np.array([[[-1, 99], [1, 0], [2, 1]]])
    force_i = np.array([[[np.inf, np.nan, 1], [1, 2, -3], [4, 5, 6]]], dtype)
    with np.errstate(all='raise'):
        check_by_particle(pair, force_i, np.array([[False, True, False]]), 3)


@pytest.mark.parametrize('nparticle', [0, 3])
def test_empty_slots(dtype, nparticle):
    check_by_particle(np.empty((7, 0, 2), int), np.empty((7, 0, 3), dtype), np.empty((7, 0), bool), nparticle)


@pytest.mark.parametrize('pair', [[-1, 0], [0, 2], [1, 1]])
def test_invalid_active_pair(dtype, pair):
    with pytest.raises(ValueError, match='distinct particle IDs'):
        sph_pair_force_gather([[pair]], np.ones((1, 1, 3), dtype), [[True]], 2)
