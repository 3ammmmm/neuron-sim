import numpy as np
import pytest

from neuron_sim.rigid.integrators.rk4_increment import rk4_increment


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("stage,factor", [(0, 1), (1, 2), (2, 2), (3, 1)])
def test_isolated_stage(dtype, stage, factor):
    qvel = np.zeros((1, 4, 6), dtype=dtype)
    qvel[0, stage] = [6, -12, 18, 0, 24, -30]
    qacc = -2 * qvel
    act_dot = qvel[:, :, :1] * 3

    position, velocity, activation = rk4_increment(qvel, qacc, act_dot, 1.0)
    expected = np.array([[1, -2, 3, 0, 4, -5]], dtype=dtype) * factor
    np.testing.assert_array_equal(position, expected, strict=True)
    np.testing.assert_array_equal(velocity, -2 * expected, strict=True)
    np.testing.assert_array_equal(activation, np.array([[3 * factor]], dtype=dtype), strict=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("na", [0, 2])
def test_constant_rates_per_environment(dtype, na):
    qvel = np.array([[6, -12], [0, 24], [-18, 30]], dtype=dtype)
    qacc = qvel[::-1]
    act_dot = -qvel[:, :na]
    stages = [np.broadcast_to(rate[:, None], (3, 4, rate.shape[1])) for rate in (qvel, qacc, act_dot)]

    increments = rk4_increment(*stages, timestep=0.25)
    for actual, rate in zip(increments, (qvel, qacc, act_dot), strict=True):
        np.testing.assert_array_equal(actual, rate / 4, strict=True)
