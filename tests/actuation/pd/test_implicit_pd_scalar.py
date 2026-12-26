"""Independent position, momentum and end-state feedback equations for one DoF."""

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.actuation.pd import implicit_pd_scalar

pytestmark = pytest.mark.parametrize("dtype", [np.float64, np.float32])

CASES = {
    "free": (2, -1, 3, 4, -2, 0, 0, 0, 0.25),
    "external_only": (4, 1, -1, 3, 1, 0, 0, -8, 0.5),
    "damping": (1, 2, -3, -1, 0, 0, 6, 0, 0.5),
    "position": (2, -1, 2, 4, 5, 12, 0, 0, 0.125),
    "moving_target": (0.75, 1, -2, -3, 2.5, 4, 3, 1, 0.25),
    "small_step": (0.12, -0.3, 0.6, 1.1, -0.9, 31, 1.3, -2.1, 0.003),
    "heavy": (37, 2.5, -4, -1, 3, 17, 8, -11, 0.75),
    "stiff": (1, 0, 0, 1057 / 1024, 0, 65536, 256, 0, 0.125),
    "balanced": (3, 1, 0, 2, -1, 6, 2, -4, 0.5),
}


def _reference(row):
    mass, pos, vel, goal, speed, kp, kd, load, dt = row.astype(np.float64)
    matrix = [[1, -dt, 0], [0, mass, -dt], [kp, kd, 1]]
    rhs = [pos, mass * vel + dt * load, kp * goal + kd * speed]
    return np.linalg.solve(matrix, rhs)


def _check(inputs, dtype):
    original = inputs.copy()
    pos_new, vel_new, force = implicit_pd_scalar.step(*inputs)
    np.testing.assert_array_equal(inputs, original)
    expected = np.apply_along_axis(_reference, 0, inputs)
    mass, pos, vel, goal, speed, kp, kd, load, dt = inputs
    balance = pos + dt * vel_new, vel + dt * (force + load) / mass
    for ref_pos, ref_vel in (expected[:2], balance):
        testing.assert_fields(
            {"qpos": pos_new, "qvel": vel_new}, {"qpos": ref_pos, "qvel": ref_vel},
            "integrate_euler", dtype=dtype,
        )
    for reference in (expected[2], kp * (goal - pos_new) + kd * (speed - vel_new)):
        testing.assert_fields({"actuator_force": force}, {"actuator_force": reference}, "actuation", dtype=dtype)
    return pos_new, vel_new, force


@pytest.mark.parametrize("case", CASES)
def test_equations(case, dtype):
    _check(np.array(CASES[case], dtype=dtype), dtype)


def test_mixed_batch(dtype):
    inputs = np.array(list(CASES.values()), dtype=dtype).T
    result = _check(inputs, dtype)
    order = np.arange(129) * 7 % inputs.shape[1]
    reordered = _check(inputs[:, order], dtype)
    np.testing.assert_array_equal(reordered, np.asarray(result)[:, order])


def test_feedback_time_exact(dtype):
    inputs = np.array([1, 0, 1, 5, 0, 2, 1, 1, 1], dtype=dtype)
    mass, pos, vel, goal, speed, kp, kd, load, dt = inputs
    explicit = vel + dt * (kp * (goal - pos) + kd * (speed - vel) + load) / mass
    damping_only = (mass * vel + dt * (kp * (goal - pos) + kd * speed + load)) / (mass + dt * kd)
    result = _check(inputs, dtype)
    np.testing.assert_array_equal(result, [3, 3, 1])
    assert explicit == 11 and damping_only == 6 and result[1] == 3


@pytest.mark.parametrize("index,value", [(0, 0), (8, -1), (5, -1), (6, -1)])
def test_invalid_batch(index, value, dtype):
    inputs = np.array(list(CASES.values()), dtype=dtype).T
    inputs[index, -1] = value
    with pytest.raises(ValueError):
        implicit_pd_scalar.step(*inputs)
