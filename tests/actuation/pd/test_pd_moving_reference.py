"""Prescribed-frame motion checked against MuJoCo and a dense velocity solve.

Run the same local trajectories through both NKI execution levels.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.actuation.pd.pd_moving_reference import reference as pd_moving_reference
from neuron_sim.actuation.pd.pd_moving_reference import reference as numpy_ref

IDENTITY = [1, 0, 0, 0]


def _compare(actual, expected, field):
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    if actual.dtype == np.float32:
        bound = 16 * np.finfo(np.float32).eps * (np.abs(expected) + 1)
        ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
        assert ratio <= 1, (field, ratio)
    else:
        segments = {"qpos": "integrate_euler", "qvel": "integrate_euler", "qacc_smooth": "solve_m"}
        testing.assert_fields({field: actual}, {field: expected}, segments.get(field, "actuation"))


def _inputs(dtype, nenv, nv):
    rng = np.random.default_rng(15015)

    def sample(*shape):
        return rng.uniform(-0.4, 0.4, (nenv, *shape)).astype(dtype)

    def quat():
        normal = rng.standard_normal((nenv, 4))
        return (normal / np.linalg.norm(normal, axis=1, keepdims=True)).astype(dtype)

    basis = sample(nv, nv)
    return dict(xpos=sample(3), xquat=quat(), jac=sample(nv, 6), qvel=sample(nv),
                mass_response=basis @ basis.swapaxes(1, 2) + np.eye(nv, dtype=dtype),
                ref_xpos=sample(3), ref_xquat=quat(), ref_vel=sample(6),
                target_xpos=sample(3), target_xquat=quat(), target_vel=sample(6),
                kp=0.8 + sample(6), kd=1 + sample(6), timestep=0.2 + sample() / 4,
                enabled=sample(6) > -0.3, force_min=sample(nv) - 0.5, force_max=sample(nv) + 0.5)


def _dense(xpos, xquat, jac, qvel, mass_response, ref_xpos, ref_xquat, ref_vel,
           target_xpos, target_xquat, target_vel, kp, kd, timestep, enabled, force_min, force_max):
    for quat in (xquat, ref_xquat, target_xquat):
        mujoco.mju_normalize4(quat)
    position, orientation = np.empty(3), np.empty(4)
    mujoco.mju_mulPose(position, orientation, ref_xpos, ref_xquat, target_xpos, target_xquat)
    carried = np.empty(6)
    mujoco.mju_transformSpatial(carried, np.roll(ref_vel, 3), 0, position, ref_xpos, np.eye(3).ravel())
    relative = np.empty(6)
    mujoco.mju_rotVecQuat(relative[:3], target_vel[:3], ref_xquat)
    mujoco.mju_rotVecQuat(relative[3:], target_vel[3:], ref_xquat)
    twist = np.roll(carried, 3) + relative

    local, rotation = np.empty(3), np.empty(3)
    mujoco.mju_subQuat(local, orientation, xquat)
    mujoco.mju_rotVecQuat(rotation, local, xquat)
    error = np.concatenate((position - xpos, rotation))
    response = jac.T @ mass_response @ jac
    valid = enabled & ((kp + kd) > 0) & (np.diag(response) > 0)
    bias = valid * (kp * error + kd * twist)
    slope = (valid * (kd + timestep * kp))[:, None] * jac.T
    impulse = timestep * mass_response @ jac
    predicted = np.linalg.solve(np.eye(qvel.size) + impulse @ slope, qvel + impulse @ bias)
    feedback = bias - slope @ predicted
    raw = jac @ feedback
    submitted = np.where(np.any(jac[:, valid], axis=1), np.clip(raw, force_min, force_max), 0)
    qacc = mass_response @ submitted
    delta = timestep * qacc
    end = qvel + delta
    velocity = jac.T @ end
    mujoco.mju_rotVecQuat(local, velocity[3:], xquat * [1, -1, -1, -1])
    mujoco.mju_quatIntegrate(xquat, local, timestep)
    return (position, orientation, twist, error, response, feedback, raw, submitted, qacc,
            delta, end, velocity, xpos + timestep * velocity[:3], xquat, valid)


def _reference_check(inputs):
    rows = [_dense(**{key: value[index].astype(bool if key == "enabled" else float)
                      for key, value in inputs.items()}) for index in range(len(inputs["qvel"]))]
    expected = tuple(map(np.stack, zip(*rows, strict=True)))
    result = pd_moving_reference.step(**inputs)
    fields = ("qpos", "qpos", "qvel", "qpos", "qacc_smooth", "actuator_force", "qfrc_actuator",
              "qfrc_actuator", "qacc_smooth", "qvel", "qvel", "qvel", "qpos", "qpos")
    for actual, reference, field in zip(result[:-1], expected[:-1], fields, strict=True):
        assert actual.dtype == inputs["mass_response"].dtype
        _compare(actual, reference, field)
    np.testing.assert_array_equal(result.valid, expected[-1], strict=True)
    np.testing.assert_array_equal(result.feedback[~result.valid], 0)
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv,nv", [(1, 2), (7, 8), (129, 5)])
def test_dense_batch(dtype, nenv, nv):
    _reference_check(_inputs(dtype, nenv, nv))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("frame,offset,relative,expected", [
    ([1, 2, 3, 0, 0, 0], [2, 0, 0], 0, [1, 2, 3, 0, 0, 0]),
    ([0, 0, 0, 0, 0, 3], [0, 0, 0], 0, [0, 0, 0, 0, 0, 3]),
    ([0, 0, 0, 0, 0, 3], [2, 0, 0], 0, [-6, 0, 0, 0, 0, 3]),
    (0, [2, 0, 0], [1, 2, 0, 3, 0, 0], [0, 1, 2, 0, 3, 0]),
    ([1, 0, 0, 0, 0, 3], [2, 0, 0], [0, 0, 5, 0, -3, 0], [0] * 6),
], ids=["translation", "spin", "eccentric", "relative", "cancel"])
def test_transport(dtype, frame, offset, relative, expected):
    result = pd_moving_reference.step(0, IDENTITY, np.eye(6)[None], [3, -1, 2], [0.5] * 4, frame,
                                      np.zeros((1, 6)), np.eye(6, dtype=dtype)[None], offset,
                                      IDENTITY, relative, 0, 1, 1)
    np.testing.assert_array_equal(result.target_xpos, [[3, offset[0] - 1, 2]])
    np.testing.assert_array_equal(result.target_vel, [expected])
    _compare(result.feedback, np.array([expected]) / 2, "actuator_force")
    _compare(result.velocity, np.array([expected]) / 2, "qvel")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["disabled", "gainless", "immobile"])
def test_no_feedback(dtype, mode):
    inputs = _inputs(dtype, 7, 4)
    inputs["force_min"].fill(0.05)
    if mode == "disabled":
        inputs["enabled"].fill(False)
    elif mode == "gainless":
        inputs["kp"].fill(0)
        inputs["kd"].fill(0)
    else:
        inputs["mass_response"].fill(0)
    result = _reference_check(inputs)
    for value in (result.valid, result.qfrc_actuator, result.qacc, result.delta_qvel):
        np.testing.assert_array_equal(value, 0)
    np.testing.assert_array_equal(result.qvel, inputs["qvel"])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("sign", [-1, 1])
def test_shared_dof_clipped(dtype, sign):
    result = pd_moving_reference.step(0, IDENTITY, [[[1, 0, 0, 0, 0, 1]]], 0, IDENTITY,
                                      [6 * sign, 0, 0, 0, 0, 0], [[0]], np.ones((1, 1, 1), dtype),
                                      0, IDENTITY, 0, 0, 1, 1, -1, 1)
    _compare(result.feedback, sign * np.array([[4, 0, 0, 0, 0, -2]]), "actuator_force")
    _compare(result.unlimited_force, [[2 * sign]], "qfrc_actuator")
    np.testing.assert_array_equal(result.qfrc_actuator, [[sign]])
    np.testing.assert_array_equal(result.velocity, [[sign, 0, 0, 0, 0, sign]])
    np.testing.assert_array_equal(result.xpos, [[sign, 0, 0]])
    _compare(result.xquat, [[np.cos(0.5), 0, 0, sign * np.sin(0.5)]], "qpos")


CASES = ("eccentric", "relative", "cancel", "limited", "half_turn", "immobile", "random", "tail129")


def _case(name):
    if name in ("random", "tail129", "immobile"):
        nenv, nv = (129, 5) if name == "tail129" else (7, 8)
        inputs = _inputs(np.float32, nenv, nv)
        if name == "immobile":
            inputs["mass_response"].fill(0)
            inputs["force_min"].fill(.05)
        return inputs
    if name == "limited":
        return dict(xpos=0, xquat=IDENTITY, jac=np.tile([1, 0, 0, 0, 0, 1], (2, 1, 1)),
                    ref_xpos=0, ref_xquat=IDENTITY, ref_vel=[[6, 0, 0, 0, 0, 0], [-6, 0, 0, 0, 0, 0]],
                    qvel=np.zeros((2, 1)), mass_response=np.ones((2, 1, 1), np.float32),
                    target_xpos=0, target_xquat=IDENTITY, target_vel=0, kp=0, kd=1,
                    timestep=1, force_min=-1, force_max=1)
    inputs = dict(xpos=0, xquat=IDENTITY, jac=np.eye(6)[None], ref_xpos=[3, -1, 2],
                  ref_xquat=[.5] * 4, ref_vel=[0, 0, 0, 0, 0, 3], qvel=np.zeros((1, 6)),
                  mass_response=np.eye(6, dtype=np.float32)[None], target_xpos=[2, 0, 0],
                  target_xquat=IDENTITY, target_vel=0, kp=0, kd=1, timestep=1)
    if name == "relative":
        inputs.update(ref_vel=0, target_vel=[1, 2, 0, 3, 0, 0], enabled=[1, 0, 1, 0, 1, 0])
    elif name == "cancel":
        inputs.update(ref_vel=[1, 0, 0, 0, 0, 3], target_vel=[0, 0, 5, 0, -3, 0])
    elif name == "half_turn":
        inputs.update(ref_xquat=IDENTITY, target_xquat=[0, 0, -1, 0], kp=1, kd=0,
                      enabled=[0, 0, 0, 1, 1, 1], force_min=.1, force_max=.5)
    return inputs


def _check(name, actual, expected):
    assert actual._fields == expected._fields
    np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
    np.testing.assert_array_equal(actual.feedback[~expected.valid], 0)
    ratios = {}
    for field in actual._fields[:-1]:
        got, want = getattr(actual, field), getattr(expected, field)
        assert got.dtype == want.dtype == np.float32 and got.shape == want.shape
        bound = 16 * np.finfo(np.float32).eps * (np.abs(want.astype(float)) + 1)
        diff = np.abs(got.astype(float) - want)
        ratio = np.max(diff / bound)
        assert ratio <= 1, (field, ratio, np.unravel_index(np.argmax(diff / bound), diff.shape))
        ratios[field] = (float(ratio), float(diff.max()))
    if name in ("eccentric", "relative", "cancel"):
        twist = {"eccentric": [-6, 0, 0, 0, 0, 3], "relative": [0, 1, 2, 0, 3, 0], "cancel": [0] * 6}
        np.testing.assert_array_equal(actual.target_vel, [twist[name]])
        np.testing.assert_array_equal(actual.target_xpos, [[3, 1, 2]])
    elif name == "limited":
        np.testing.assert_array_equal(actual.qfrc_actuator, [[1], [-1]])
        np.testing.assert_array_equal(actual.velocity, [[1, 0, 0, 0, 0, 1], [-1, 0, 0, 0, 0, -1]])
    elif name == "half_turn":
        assert actual.error[0, 4] > 0
        np.testing.assert_array_equal(actual.qfrc_actuator, expected.qfrc_actuator)
    elif name == "immobile":
        for field in ("response", "feedback", "unlimited_force", "qfrc_actuator", "qacc", "delta_qvel", "qvel"):
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))


@pytest.mark.simulator
@pytest.mark.parametrize("name", CASES)
def test_nki(name):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_moving_reference import kernel as pd_moving_reference

    inputs = _case(name)
    with _testing.simulator_only():
        actual = pd_moving_reference.step(**inputs)
    _check(name, actual, numpy_ref.step(**inputs))


@pytest.mark.compiled
@pytest.mark.parametrize("name", CASES)
def test_trn2(name, tmp_path):
    from neuron_sim.actuation.pd.pd_moving_reference import kernel as pd_moving_reference

    from tests.support import compiled

    inputs = _case(name)
    data = pd_moving_reference.bind(**inputs)
    kernel = pd_moving_reference.build(nv=data.jac.shape[1])
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
        assert outputs[-1].dtype == np.int32 and np.isin(outputs[-1], [0, 1]).all()
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    fields = []
    for field, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        host = getattr(data, field)
        value = np.concatenate(parts)[:data.nenv].reshape(host.shape)
        fields.append(value.astype(bool) if field == "valid" else value)
    _check(name, pd_moving_reference.MovingReferenceResult(*fields), numpy_ref.step(**inputs))
