"""Isolate each muscle formula using MuJoCo 4.1.0 C actuation.
"""

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.actuation.core.actuation_muscle import muscle_bias, muscle_dynamics, muscle_gain


def _model(mode, dtype, stateful=False):
    settings = {
        "dynamics": 'dyntype="muscle" gaintype="fixed" biastype="none" gainprm="0"',
        "gain": ('dyntype="none" gaintype="muscle" biastype="none" '
                 'gainprm="0.75 1.05 1 200 0.5 1.6 1.5 1.3 1.2"'),
        "bias": ('dyntype="none" gaintype="fixed" biastype="muscle" gainprm="0" '
                 'biasprm="0.75 1.05 1 200 0.5 1.6 1.5 1.3 1.2"'),
    }
    if stateful:
        settings["gain"] = settings["gain"].replace('dyntype="none"', 'dyntype="muscle"')
    actuators = "".join(f'<general joint="slide" lengthrange="0 1" {settings[mode]}/>' for _ in range(4))
    mjm = mujoco.MjModel.from_xml_string(f"""
      <mujoco><worldbody><body><joint name="slide" type="slide"/>
      <geom type="sphere" size="0.1" mass="1"/></body></worldbody>
      <actuator>{actuators}</actuator></mujoco>""")
    lengthrange = np.array([[0.2, 1.4], [-0.5, 1.5], [0.4, 2.2], [-1, 0.5]], dtype=dtype)
    acc0 = np.array([0.7, 1.3, 2.1, 0.4], dtype=dtype)
    prm = np.array([
        [0.7, 1.3, 80, 100, 0.5, 1.6, 1.5, 1.3, 1.2],
        [0.6, 1.5, -1, 90, 0.4, 1.8, 2.0, 1.1, 1.6],
        [0.8, 1.6, 25, 120, 0.6, 1.5, 0.7, 2.0, 1.4],
        [0.5, 1.4, -2, 70, 0.3, 2.0, 1.1, 1.7, 1.8],
    ], dtype=dtype)
    mjm.actuator_lengthrange[:] = lengthrange
    mjm.actuator_acc0[:] = acc0
    mjm.actuator_gainprm[:, :9] = prm if mode == "gain" else 0
    mjm.actuator_biasprm[:, :9] = prm if mode == "bias" else 0
    return mjm, lengthrange, acc0, prm


def _call(function, *inputs):
    before = [value.copy() for value in inputs]
    for value in inputs:
        value.flags.writeable = False
    with np.errstate(all="raise"):
        result = function(*inputs)
    for value, original in zip(inputs, before, strict=True):
        np.testing.assert_array_equal(value, original)
        assert not np.shares_memory(result, value)
    assert result.dtype == inputs[0].dtype
    assert result.shape == inputs[0].shape
    return result


def _pattern(values, nenv, dtype):
    indices = np.arange(nenv * 4).reshape(nenv, 4) % len(values)
    return np.asarray(values, dtype=dtype)[indices]


def _force_reference(mjm, length, vel, ctrl):
    result = []
    for lengths, velocities, controls in zip(length, vel, ctrl, strict=True):
        source = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, source)
        source.actuator_length[:] = lengths
        source.actuator_velocity[:] = velocities
        source.ctrl[:] = controls
        mujoco.mj_fwdActuation(mjm, source)
        result.append(source.actuator_force.copy())
    return np.asarray(result)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("switch", ["hard", "smooth", "threshold"])
def test_dynamics_c(dtype, nenv, switch):
    mjm, _, _, _ = _model("dynamics", dtype)
    prm = np.array([[0.01, 0.04, 0], [0.03, 0.06, 0],
                    [0.02, 0.08, 0], [0.015, 0.05, 0]], dtype=dtype)
    if switch == "smooth":
        prm[:, 2] = [0.2, 0.4, 0.6, 0.8]
    elif switch == "threshold":
        prm[:, 2] = [0, 0.5e-15, 1e-15, 2e-15]
    mjm.actuator_dynprm[:, :3] = prm
    ctrl = _pattern([-0.3, 0, 1.3, 1, 0.8, 0.2, 0.5, 0.55, 0.45, 0.4, 0.6, 0.5], nenv, dtype)
    act = _pattern([0.2, 0, 0.8, 1, 0.2, 0.8, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], nenv, dtype)
    act[-1, :2] = [-0.2, 1.2]
    expected = []
    for controls, activations in zip(ctrl, act, strict=True):
        source = mujoco.MjData(mjm)
        source.ctrl[:] = controls
        source.act[:] = activations
        mujoco.mj_fwdActuation(mjm, source)
        expected.append(source.act_dot.copy())
    result = _call(muscle_dynamics, ctrl, act, prm)
    assert_fields({"act_dot": result}, {"act_dot": np.asarray(expected)}, "actuation", dtype=dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("curve", ["length", "velocity", "mixed"])
def test_gain_c(dtype, nenv, curve):
    mjm, lengthrange, acc0, prm = _model("gain", dtype)
    coordinate = _pattern([-0.1, 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.1], nenv, dtype)
    normalized = np.where(coordinate <= 1,
                          prm[:, 4] + coordinate * (1 - prm[:, 4]),
                          1 + (coordinate - 1) * (prm[:, 5] - 1))
    velocity = _pattern([-1.2, -1, -0.5, 0, 0.5, 1, 1.5], nenv, dtype)
    velocity = np.where(velocity > 0, velocity * (prm[:, 8] - 1), velocity)
    if curve == "length":
        velocity.fill(0)
    elif curve == "velocity":
        normalized.fill(1)
    optimum = (lengthrange[:, 1] - lengthrange[:, 0]) / (prm[:, 1] - prm[:, 0])
    length = lengthrange[:, 0] + (normalized - prm[:, 0]) * optimum
    vel = velocity * optimum * prm[:, 6]
    ctrl = np.ones_like(length)
    expected = _force_reference(mjm, length, vel, ctrl)
    result = _call(muscle_gain, length, vel, lengthrange, acc0, prm)
    assert_fields({"actuator_force": result}, {"actuator_force": expected}, "actuation", dtype=dtype)
    assert np.any(expected < 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_bias_c(dtype, nenv):
    mjm, lengthrange, acc0, prm = _model("bias", dtype)
    coordinate = _pattern([-0.5, 0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3], nenv, dtype)
    normalized = 1 + coordinate * (prm[:, 5] - 1)
    optimum = (lengthrange[:, 1] - lengthrange[:, 0]) / (prm[:, 1] - prm[:, 0])
    length = lengthrange[:, 0] + (normalized - prm[:, 0]) * optimum
    vel = np.zeros_like(length)
    ctrl = _pattern([0, 0.3, 0.7, 1], nenv, dtype)
    expected = _force_reference(mjm, length, vel, ctrl)
    result = _call(muscle_bias, length, lengthrange, acc0, prm)
    assert_fields({"actuator_force": result}, {"actuator_force": expected}, "actuation", dtype=dtype)
    assert np.any(expected < 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["gain", "bias"])
def test_exact_boundaries_c(dtype, mode):
    mjm, lengthrange, acc0, prm = _model(mode, dtype)
    lengthrange[:] = [0, 1]
    prm[:, :2] = [0, 1]
    prm[:, 4] = [0.5, 0.25, 0.75, 0]
    prm[:, 5] = [1.5, 2, 1.25, 3]
    prm[:, 6] = 1
    prm[:, 8] = [1, 1.5, 2, 3]
    lower_mid = (prm[:, 4] + 1) * 0.5
    upper_mid = (prm[:, 5] + 1) * 0.5
    length = np.stack([prm[:, 4] - 0.125, prm[:, 4], lower_mid,
                       np.ones(4, dtype=dtype), upper_mid, prm[:, 5], prm[:, 5] + 0.125])
    if mode == "gain":
        velocity = np.broadcast_to(np.array([-1.5, -1, -0.5, 0, 0.25, 0.5, 1], dtype=dtype)[:, None],
                                   length.shape).copy()
        length, vel = np.repeat(length, 7, axis=0), np.tile(velocity, (7, 1))
        mjm.actuator_gainprm[:, :9] = prm
        mjm.actuator_lengthrange[:] = lengthrange
        expected = _force_reference(mjm, length, vel, np.ones_like(length))
        result = _call(muscle_gain, length, vel, lengthrange, acc0, prm)
    else:
        mjm.actuator_biasprm[:, :9] = prm
        mjm.actuator_lengthrange[:] = lengthrange
        expected = _force_reference(mjm, length, np.zeros_like(length), np.zeros_like(length))
        result = _call(muscle_bias, length, lengthrange, acc0, prm)
    assert_fields({"actuator_force": result}, {"actuator_force": expected}, "actuation", dtype=dtype)
    assert np.any(expected == 0) and np.any(expected < 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_smoothing_endpoints_and_minimum_timescale_c(dtype):
    mjm, _, _, _ = _model("dynamics", dtype)
    prm = np.array([[0, 0, 0], [0.02, 0.06, 0.25],
                    [0.03, 0.07, 0.5], [0.015, 0.08, 1]], dtype=dtype)
    mjm.actuator_dynprm[:, :3] = prm
    offsets = np.array([-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75], dtype=dtype)[:, None]
    act = np.full((7, 4), 0.5, dtype=dtype)
    ctrl = act + offsets * np.where(prm[:, 2] == 0, 1, prm[:, 2])
    expected = []
    for controls, activations in zip(ctrl, act, strict=True):
        source = mujoco.MjData(mjm)
        source.ctrl[:] = controls
        source.act[:] = activations
        mujoco.mj_fwdActuation(mjm, source)
        expected.append(source.act_dot.copy())
    result = _call(muscle_dynamics, ctrl, act, prm)
    assert_fields({"act_dot": result}, {"act_dot": np.asarray(expected)}, "actuation", dtype=dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gain_at_different_activation_levels_c(dtype):
    mjm, lengthrange, acc0, prm = _model("gain", dtype, stateful=True)
    length = np.array([[0.6, 0.8, 1.2, -0.1]] * 7, dtype=dtype)
    vel = _pattern([-0.3, 0, 0.2, 0.5, -0.7], 7, dtype)
    act = _pattern([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1], 7, dtype)
    expected = []
    for lengths, velocities, activations in zip(length, vel, act, strict=True):
        source = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, source)
        source.actuator_length[:] = lengths
        source.actuator_velocity[:] = velocities
        source.act[:] = activations
        mujoco.mj_fwdActuation(mjm, source)
        expected.append(source.actuator_force.copy())
    result = _call(muscle_gain, length, vel, lengthrange, acc0, prm) * act
    assert_fields({"actuator_force": result}, {"actuator_force": np.asarray(expected)},
                  "actuation", dtype=dtype)
