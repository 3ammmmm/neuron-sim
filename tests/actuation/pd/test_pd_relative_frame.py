"""MuJoCo pose algebra and independent end-velocity equations for relative PD.

Dynamic two-frame inputs through the simulator and the lowered trn2 program.
"""

from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.actuation.pd.pd_relative_frame import reference as pd_relative_frame
from neuron_sim.actuation.pd.pd_relative_frame import reference as numpy_ref


def _inputs(dtype, nenv=1, nv=5):
    rng = np.random.default_rng(76)

    def sample(*shape):
        return rng.uniform(-0.4, 0.4, (nenv, *shape)).astype(dtype)

    def quat():
        value = sample(4)
        return value / np.linalg.norm(value, axis=1, keepdims=True)

    basis = sample(nv, nv)
    return dict(xpos=sample(3), xquat=quat(), jac=sample(nv, 6), ref_xpos=sample(3),
                ref_xquat=quat(), ref_jac=sample(nv, 6), qvel=sample(nv),
                mass_response=basis @ basis.swapaxes(1, 2) + np.eye(nv, dtype=dtype),
                target_xpos=sample(3), target_xquat=quat(), target_vel=sample(6),
                kp=0.8 + sample(6), kd=1 + sample(6), enabled=sample(6) > -0.3,
                timestep=0.1 + sample() / 5, force_min=sample(nv) - 0.4, force_max=sample(nv) + 0.4)


def _matrix(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _reference_dense(xpos, xquat, jac, ref_xpos, ref_xquat, ref_jac, qvel, mass_response,
                     target_xpos, target_xquat, target_vel, kp, kd, enabled, timestep, force_min, force_max):
    for quat in (ref_xquat, xquat, target_xquat):
        mujoco.mju_normalize4(quat)
    inverse = np.empty(4)
    current = np.empty(4)
    mujoco.mju_negQuat(inverse, ref_xquat)
    mujoco.mju_mulQuat(current, inverse, xquat)
    axes = _matrix(inverse)
    position = axes @ (xpos - ref_xpos)
    local = np.empty(3)
    mujoco.mju_subQuat(local, target_xquat, current)
    error = np.r_[target_xpos - position, _matrix(current) @ local]

    first, second, third = position
    skew = np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])
    rotate = np.kron(np.eye(2), axes)
    transport = np.eye(6)
    transport[:3, 3:] = -skew
    task = rotate @ jac.T - transport @ rotate @ ref_jac.T
    response = task @ mass_response @ task.T
    valid = enabled & (kp + kd > 0) & (response.diagonal() > 0)
    slope = np.diag(valid * (kd + timestep * kp))
    bias = valid * (kp * error + kd * target_vel)
    system = np.eye(qvel.size) + timestep * mass_response @ task.T @ slope @ task
    predicted = np.linalg.solve(system, qvel + timestep * mass_response @ task.T @ bias)
    feedback = bias - slope @ task @ predicted
    raw = task.T @ feedback
    submitted = np.clip(raw, force_min, force_max)
    submitted[~task[valid].any(axis=0)] = 0
    acc = mass_response @ submitted
    end = qvel + timestep * acc
    return (position, current, task.T, task @ qvel, error, response, feedback, raw,
            submitted, acc, timestep * acc, end, task @ end, valid)


def _reference_compare(actual, expected, field):
    assert actual.shape == expected.shape
    if actual.dtype == np.float32:
        bound = 16 * np.finfo(np.float32).eps * (np.abs(expected) + 1)
        ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
        assert ratio <= 1, (field, ratio)
    else:
        segment = {"qpos": "integrate_euler", "qvel": "integrate_euler", "qacc_smooth": "solve_m"}
        testing.assert_fields({field: actual}, {field: expected}, segment.get(field, "actuation"))


def _reference_check(inputs):
    rows = [_reference_dense(**{key: value[index].astype(bool if key == "enabled" else float)
                                for key, value in inputs.items()}) for index in range(len(inputs["qvel"]))]
    expected = tuple(map(np.stack, zip(*rows, strict=True)))
    result = pd_relative_frame.step(**inputs)
    fields = ("qpos", "qpos", "qvel", "qvel", "qpos", "qacc_smooth", "actuator_force",
              "qfrc_actuator", "qfrc_actuator", "qacc_smooth", "qvel", "qvel", "qvel")
    for actual, reference, field in zip(result[:-1], expected[:-1], fields, strict=True):
        assert actual.dtype == inputs["mass_response"].dtype
        _reference_compare(actual, reference, field)
    np.testing.assert_array_equal(result.valid, expected[-1], strict=True)
    np.testing.assert_array_equal(result.feedback[~result.valid], 0)
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv,nv", [(1, 2), (7, 9), (129, 5)])
def test_dense(dtype, nenv, nv):
    _reference_check(_inputs(dtype, nenv, nv))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_stationary_reference(dtype):
    inputs = _inputs(dtype, 7)
    inputs["ref_jac"].fill(0)
    _reference_check(inputs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["coincident", "zero_gain", "immobile"])
def test_no_drive(dtype, mode):
    inputs = _inputs(dtype, 7)
    inputs["force_min"].fill(1)
    inputs["force_max"].fill(2)
    if mode == "coincident":
        for key in ("xpos", "xquat", "jac"):
            inputs["ref_" + key] = inputs[key].copy()
    elif mode == "zero_gain":
        inputs["kp"].fill(0)
        inputs["kd"].fill(0)
    else:
        inputs["mass_response"].fill(0)
    result = _reference_check(inputs)
    np.testing.assert_array_equal(result.qfrc_actuator, 0)
    np.testing.assert_array_equal(result.qvel, inputs["qvel"])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_common_world_transform(dtype):
    inputs = _inputs(dtype, 7)
    original = _reference_check(inputs)
    rotation = np.full(4, 0.5)
    for prefix in ("", "ref_"):
        inputs[prefix + "xpos"] = np.roll(inputs[prefix + "xpos"], 1, axis=1) + np.array([1, -1, 2], dtype)
        blocks = inputs[prefix + "jac"].reshape(7, -1, 3)
        blocks[:] = np.roll(blocks, 1, axis=2)
        for quat in inputs[prefix + "xquat"]:
            rotated = np.empty(4)
            mujoco.mju_mulQuat(rotated, rotation, quat.astype(float))
            quat[:] = rotated
    moved = _reference_check(inputs)
    for key in ("xpos", "xquat", "jac", "velocity", "feedback", "qfrc_actuator", "qvel"):
        _reference_compare(getattr(moved, key), getattr(original, key).astype(float), "qvel")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_common_rigid_twist(dtype):
    identity = [1, 0, 0, 0]
    reference = np.eye(6, dtype=dtype)[None]
    body = reference.copy()
    body[0, 4, 2] = -2
    body[0, 5, 1] = 2
    result = pd_relative_frame.step([2, 0, 0], identity, body, 0, identity, reference,
                                    [[1, 2, 3, 4, 5, 6]], reference, 0, identity, 0, 1, 1, 0.1)
    np.testing.assert_array_equal(result.jac, 0)
    np.testing.assert_array_equal(result.velocity, 0)
    np.testing.assert_array_equal(result.qfrc_actuator, 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("sign", [-1, 1])
def test_reference_velocity_and_clipped_reaction(dtype, sign):
    identity = [1, 0, 0, 0]
    jac = np.zeros((1, 2, 6), dtype)
    jac[0, 0, 0] = 1
    result = pd_relative_frame.step(0, identity, jac, 0, identity, jac[:, ::-1], [[0, sign * 6]],
                                    np.eye(2, dtype=dtype)[None], 0, identity, 0, 0, 1, 1,
                                    [-1, -3], [1, 3])
    _reference_compare(result.velocity, sign * np.array([[-6., 0, 0, 0, 0, 0]]), "qvel")
    _reference_compare(result.unlimited_force, sign * np.array([[2., -2]]), "qfrc_actuator")
    _reference_compare(result.qfrc_actuator, sign * np.array([[1., -2]]), "qfrc_actuator")
    _reference_compare(result.qvel, sign * np.array([[1., 4]]), "qvel")
    _reference_compare(result.end_velocity, sign * np.array([[-3., 0, 0, 0, 0, 0]]), "qvel")


IDENTITY = [1, 0, 0, 0]
BOUND = 16 * np.finfo(np.float32).eps


def _compare(name, actual, expected):
    assert actual.shape == expected.shape
    if name == "valid":
        np.testing.assert_array_equal(actual, expected)
        return
    assert actual.dtype == expected.dtype == np.float32
    reference = expected.astype(np.float64)
    error = np.abs(actual - reference)
    ratio = error / (BOUND * (np.abs(reference) + 1))
    assert np.all(ratio <= 1), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.fixture(params=["nki", pytest.param("compiled", marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_relative_frame import kernel as pd_relative_frame

    serial = 0

    def run(kernel, data):
        nonlocal serial
        assert kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == "nki":
            with _testing.simulator_only():
                result = kernel.simulate(data)
            return pd_relative_frame.RelativeResult(*(getattr(result, name) for name in kernel.writes))
        from tests.support import compiled

        compiler = compiled.fresh()
        chunks = {name: [] for name in kernel.writes}
        for args in kernel.batches(data):
            folder = tmp_path / str(serial)
            serial += 1
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
            for name, value in zip(kernel.writes, outputs, strict=True):
                shape = getattr(data, name).shape[1:]
                chunks[name].append(value.reshape(128 * kernel.G, *shape))
        return pd_relative_frame.RelativeResult(*(np.concatenate(chunks[name])[:data.nenv] for name in kernel.writes))

    return run


def _check(launch, kernel, data):
    expected = numpy_ref.step(*(getattr(data, name) for name in kernel.reads))
    result = launch(kernel, data)
    assert kernel.writes == expected._fields
    for name in expected._fields:
        _compare(name, getattr(result, name), getattr(expected, name))
    np.testing.assert_array_equal(result.feedback[~expected.valid], 0)
    inactive = ~expected.valid.any(axis=1)
    for name in ("qfrc_actuator", "qacc", "delta_qvel", "qvel"):
        np.testing.assert_array_equal(getattr(result, name)[inactive], getattr(expected, name)[inactive])
    return result


def _dense(nenv, nv):
    from neuron_sim.actuation.pd.pd_relative_frame import kernel as pd_relative_frame

    rng = np.random.default_rng(176)

    def sample(*shape):
        return rng.uniform(-0.4, 0.4, (nenv, *shape)).astype(np.float32)

    def quat():
        value = sample(4)
        return value / np.linalg.norm(value, axis=1, keepdims=True)

    basis = sample(nv, nv)
    mass = basis @ basis.swapaxes(1, 2) + np.eye(nv, dtype=np.float32)
    return pd_relative_frame.bind(sample(3), quat(), sample(nv, 6), sample(3), quat(), sample(nv, 6),
                                  sample(nv), mass, sample(3), quat(), sample(6), 1 + sample(6), 1 + sample(6),
                                  0.2 + sample() / 4, sample(nv) - 0.4, sample(nv) + 0.4, sample(6) > -0.3)


@pytest.mark.simulator
@pytest.mark.parametrize(("nenv", "nv"), [(1, 1), (129, 5)])
def test_dense_joint_solve(launch, nenv, nv):
    from neuron_sim.actuation.pd.pd_relative_frame import kernel as pd_relative_frame

    data = _dense(nenv, nv)
    result = _check(launch, pd_relative_frame.build(nv=nv), data)
    assert np.any(result.response[:, :3, 3:] != 0)
    if nenv > 128:
        assert not np.array_equal(result.qvel[0], result.qvel[-1])


@pytest.mark.simulator
def test_switch_reference(launch):
    from neuron_sim.actuation.pd.pd_relative_frame import kernel as pd_relative_frame

    data = _dense(7, 4)
    kernel = pd_relative_frame.build(nv=4)
    first = _check(launch, kernel, data)
    second = data.replace(ref_xpos=data.ref_xpos[::-1], ref_xquat=data.ref_xquat[::-1], ref_jac=data.ref_jac[::-1])
    assert second.mass_response is data.mass_response and second.world_jac is data.world_jac
    changed = _check(launch, kernel, second)
    assert not np.array_equal(first.feedback[0], changed.feedback[0])
    np.testing.assert_array_equal(first.qvel[3], changed.qvel[3])


def _common():
    from neuron_sim.actuation.pd.pd_relative_frame import kernel as pd_relative_frame

    reference = np.eye(6, dtype=np.float32)[None]
    body = reference.copy()
    body[0, 4, 2], body[0, 5, 1] = -2, 2
    return pd_relative_frame.bind([2, 0, 0], IDENTITY, body, 0, IDENTITY, reference,
                                  [[1, 2, 3, 4, 5, 6]], reference, 0, IDENTITY, 0, 1, 1, 0.1, 1, 2)


@pytest.mark.simulator
def test_common_rigid_motion(launch):
    from neuron_sim.actuation.pd.pd_relative_frame import kernel as pd_relative_frame

    result = _check(launch, pd_relative_frame.build(nv=6), _common())
    for field in (result.jac, result.velocity, result.valid, result.qfrc_actuator, result.end_velocity):
        np.testing.assert_array_equal(field, 0)


@pytest.mark.simulator
def test_missing_transport_rejected(launch):
    from neuron_sim.primitives.vector_math import kernel as _math
    from neuron_sim.actuation.pd.pd_relative_frame import kernel as pd_relative_frame

    cross = _math.emit_cross

    def omit_transport(cx, left, right):
        if left.shape[0] == 6:
            return cx.binary("fill", left, 0.)
        return cross(cx, left, right)

    with patch.object(_math, "emit_cross", omit_transport):
        broken = pd_relative_frame.build(nv=6)
    data = _common()
    expected = numpy_ref.step(*(getattr(data, name) for name in broken.reads))
    result = launch(broken, data)
    np.testing.assert_array_equal(result.velocity[0, 1:3], [12, -10])
    with pytest.raises(AssertionError, match="velocity"):
        _compare("velocity", result.velocity, expected.velocity)


@pytest.mark.simulator
def test_clipped_reaction(launch):
    from neuron_sim.actuation.pd.pd_relative_frame import kernel as pd_relative_frame

    jac = np.zeros((2, 2, 6), np.float32)
    jac[:, 0, 0] = 1
    mass = np.broadcast_to(np.eye(2, dtype=np.float32), (2, 2, 2))
    data = pd_relative_frame.bind(0, IDENTITY, jac, 0, IDENTITY, jac[:, ::-1], [[0, 6], [0, -6]], mass,
                                  0, IDENTITY, 0, 0, 1, 1, [-1, -3], [1, 3])
    result = _check(launch, pd_relative_frame.build(nv=2), data)
    sign = np.array([[1], [-1]], np.float32)
    _compare("unlimited_force", result.unlimited_force, sign * np.array([2, -2], np.float32))
    np.testing.assert_array_equal(result.qfrc_actuator[:, :1], sign)
    _compare("qvel", result.qvel, sign * np.array([1, 4], np.float32))
    _compare("end_velocity", result.end_velocity[:, :1], sign * -3)


@pytest.mark.simulator
def test_masks_and_half_turn(launch):
    from neuron_sim.actuation.pd.pd_relative_frame import kernel as pd_relative_frame

    data = _dense(4, 3)
    mass = data.mass_response.copy()
    mass[0] = 0
    gains = np.ones((4, 6), np.float32)
    gains[1] = 0
    enabled = np.ones((4, 6), bool)
    enabled[2] = False
    identity = np.broadcast_to(np.array(IDENTITY, np.float32), (4, 4))
    targets = np.array([[0, -1, 1, 0], [0, 1, -1, 0], [0, 0, 0, -1], [0, 0, -1, 0]], np.float32)
    targets /= np.linalg.norm(targets, axis=1, keepdims=True)
    data = data.replace(world_xquat=identity, ref_xquat=identity, target_xquat=targets,
                        mass_response=mass, kp=gains, kd=gains, enabled=enabled)
    result = _check(launch, pd_relative_frame.build(nv=3), data)
    np.testing.assert_array_equal(result.valid[:3], 0)
    np.testing.assert_array_equal(result.error[0, 3:], result.error[1, 3:])
    assert result.error[0, 3] > 0 and result.error[3, 4] > 0
