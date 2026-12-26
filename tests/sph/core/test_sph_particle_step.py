"""Closed forms, isolation and pair impulses for the semi-implicit Euler step of SPH particles.
"""

import numpy as np
import pytest

from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather
from neuron_sim.sph.core.sph_particle_step import sph_particle_step

pytestmark = pytest.mark.parametrize('dtype', [np.float64, np.float32])


def check_state(result, pos, vel, bad_mass):
    new_pos, new_vel, flags = result
    np.testing.assert_array_equal(new_pos, pos, strict=True)
    np.testing.assert_array_equal(new_vel, vel, strict=True)
    np.testing.assert_array_equal(flags, np.asarray(bad_mass, bool), strict=True)


@pytest.mark.parametrize(
    'force, external, expected_vel',
    [
        pytest.param([0, 0, 0], [0, 0, 0], [[1, -2, 3], [1, -2, 3]], id='drift'),
        pytest.param([0, 0, 0], [2, 4, -8], [[2, 0, -1], [2, 0, -1]], id='uniform'),
        pytest.param([8, -4, 2], [2, 4, -8], [[4, -1, -0.5], [3, -0.5, -0.75]], id='mixed'),
    ],
)
def test_closed_form(dtype, force, external, expected_vel):
    pos = np.array([[[1, 0, -1], [4, 3, 2]]], dtype)
    vel = np.array([[[1, -2, 3]] * 2], dtype)
    expected_vel = np.array([expected_vel], dtype)
    expected_pos = pos + expected_vel / 2
    result = sph_particle_step(pos, vel, [[2, 4]], np.array([[force] * 2], dtype), external, 0.5, [[True, True]])
    check_state(result, expected_pos, expected_vel, [[False, False]])


def test_two_steps(dtype):
    pos = np.array([[[1, 2, 3]]], dtype)
    vel = np.array([[[2, -1, 0]]], dtype)
    first = sph_particle_step(pos, vel, [[2]], [[[4, 0, -8]]], [0, 0, 0], 0.5, [[True]])
    check_state(first, np.array([[[2.5, 1.5, 2]]], dtype), np.array([[[3, -1, -2]]], dtype), [[False]])
    second = sph_particle_step(*first[:2], [[2]], [[[-8, 8, 0]]], [0, 0, 0], 0.25, [[True]])
    check_state(second, np.array([[[3, 1.5, 1.5]]], dtype), np.array([[[2, 0, -2]]], dtype), [[False]])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_environment_isolation(dtype, nenv):
    pos = np.arange(nenv * 15, dtype=dtype).reshape(nenv, 5, 3)
    vel = -pos / 8
    mass = np.full((nenv, 5), 2, dtype)
    mass[0] = [0, -1, 0, 2, 2]
    valid = np.ones_like(mass, bool)
    valid[0, 2:4] = False
    force = np.full_like(pos, 4)
    force[0, :4] = np.inf
    external = np.arange(nenv * 3, dtype=dtype).reshape(nenv, 3)
    dt = (np.arange(nenv, dtype=dtype) + 1) % 4 / 8
    force[dt == 0] = np.inf
    expected_vel = vel + dt[:, None, None] * (2 + external[:, None, :])
    expected_pos = pos + dt[:, None, None] * expected_vel
    expected_pos[0, :4] = pos[0, :4]
    expected_vel[0, :4] = vel[0, :4]
    flags = np.zeros_like(valid)
    flags[0, :2] = True
    with np.errstate(all='raise'):
        result = sph_particle_step(pos, vel, mass, force, external, dt, valid)
    check_state(result, expected_pos, expected_vel, flags)


def test_particle_acceleration_and_nonfinite_mass(dtype):
    pos = np.zeros((1, 4, 3), dtype)
    external = np.array([[[2, 0, -4], [np.inf] * 3, [np.inf] * 3, [0, 4, 8]]], dtype)
    mass = np.array([[2, np.nan, np.inf, 4]], dtype)
    expected_vel = np.array([[[1, 0, -2], [0, 0, 0], [0, 0, 0], [0, 2, 4]]], dtype)
    with np.errstate(all='raise'):
        result = sph_particle_step(pos, pos, mass, pos, external, 0.5, np.ones_like(mass, bool))
    check_state(result, expected_vel / 2, expected_vel, [[False, True, True, False]])


def test_zero_step(dtype):
    pos = np.array([[[1, 2, 3], [4, 5, 6]]], dtype)
    vel = -pos
    with np.errstate(all='raise'):
        result = sph_particle_step(pos, vel, [[0, 2]], np.full_like(pos, np.inf), pos, 0, [[True, True]])
    check_state(result, pos, vel, [[True, False]])


def test_pair_impulses(dtype):
    pair = np.array([[[0, 1], [2, 1]]])
    force_i = np.array([[[4, -2, 8], [-2, 6, 4]]], dtype)
    force, _ = sph_pair_force_gather(pair, force_i, [[True, True]], 3)
    pos = np.array([[[1, 2, -1], [0, 3, 1], [1, 1, 1]]], dtype)
    vel = np.array([[[2, 1, 0], [-1, 3, 2], [0, 1, -2]]], dtype)
    mass = np.array([[0.5, 2, 4]], dtype)
    dt = 0.25
    momentum = mass[..., None] * vel
    expected = momentum.copy()
    for (first, second), force_on_first in zip(pair[0], force_i[0], strict=True):
        expected[0, first] += dt * force_on_first
        expected[0, second] -= dt * force_on_first
    expected_vel = expected / mass[..., None]
    expected_pos = pos + dt * expected_vel
    result = sph_particle_step(pos, vel, mass, force, [0, 0, 0], dt, np.ones_like(mass, bool))
    check_state(result, expected_pos, expected_vel, [[False] * 3])
    final_momentum = mass[..., None] * result[1]
    np.testing.assert_array_equal(final_momentum.sum(axis=1), momentum.sum(axis=1), strict=True)
