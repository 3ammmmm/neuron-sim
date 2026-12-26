"""Independent world rotation and dense end-of-step equations, then the kernel against the reference.

The kernel runs the same runtime frames on the NKI simulator and as the compiled trn2 program, including
padded tails.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.actuation.pd.implicit_orientation_pd import reference as implicit_orientation_pd
from neuron_sim.actuation.pd.implicit_orientation_pd import reference as numpy_ref
from tests.actuation.pd.test_task_position_pd import _compiled
from tests.support import fixtures as testing

CASES = ["single", "dense", "tail", "half++", "half+-", "half-+", "half--", "before", "after",
         "same", "lower", "upper", "rotate", "disabled", "dynamic", "immobile"]
LIMIT = 16 * np.finfo(np.float32).eps


def _inputs(dtype, nenv=1, nv=3):
    rng = np.random.default_rng(320)

    def sample(*shape):
        return rng.uniform(-1, 1, (nenv, *shape)).astype(dtype)

    def pose():
        quat = sample(4)
        return quat / np.linalg.norm(quat, axis=1, keepdims=True)

    factor = sample(nv, nv) / 3
    return dict(xquat=pose(), target_xquat=pose(), jacr=sample(nv, 3), qvel=sample(nv),
                mass_response=factor @ factor.swapaxes(1, 2) + np.eye(nv, dtype=dtype),
                kp=1 + sample(3), kd=1 + sample(3), target_omega=sample(3), timestep=0.15 + sample() / 10,
                force_min=-1 + sample(nv), force_max=1 + sample(nv), enabled=np.ones((nenv, 3), bool))


def _matrix(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat / np.linalg.norm(quat))
    return matrix.reshape(3, 3)


def _dense(xquat, target_xquat, jacr, qvel, mass_response, kp, kd, target_omega, timestep,
           force_min, force_max, enabled, error=None):
    if error is None:
        relative = np.empty(4)
        mujoco.mju_mat2Quat(relative, (_matrix(target_xquat) @ _matrix(xquat).T).ravel())
        error = np.empty(3)
        mujoco.mju_quat2Vel(error, relative, 1)
    response = jacr.T @ (mass_response @ jacr)
    valid = enabled & ((kp + kd) > 0) & (np.diag(response) > 0)
    spring = np.diag(kp * valid)
    damping = np.diag(kd * valid)
    identity = np.eye(3)
    system = np.block([
        [identity, timestep * jacr.T, np.zeros((3, 3))],
        [np.zeros_like(jacr), np.eye(qvel.size), -timestep * mass_response @ jacr],
        [-spring, damping @ jacr.T, identity],
    ])
    rhs = np.concatenate([error, qvel, damping @ target_omega])
    feedback = np.linalg.solve(system, rhs)[-3:]
    raw = jacr @ feedback
    submitted = np.maximum(force_min, np.minimum(force_max, raw))
    submitted[~np.any(jacr[:, valid], axis=1)] = 0
    qacc = mass_response @ submitted
    return error, response, feedback, raw, submitted, qacc, jacr.T @ qacc, valid


def _reference_compare(actual, expected, field):
    assert actual.shape == expected.shape
    if actual.dtype == np.float64:
        segment = {"qpos": "integrate_euler", "qacc_smooth": "solve_m"}.get(field, "actuation")
        testing.assert_fields({field: actual}, {field: expected}, segment, dtype=np.float64)
    else:
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(expected))
        ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
        assert ratio <= 1, (field, ratio)


def _check(inputs, error=None):
    before = {name: value.copy() for name, value in inputs.items()}
    rows = [_dense(**{name: value[index].astype(bool if name == "enabled" else float)
                      for name, value in before.items()}, error=error) for index in range(len(inputs["qvel"]))]
    expected = tuple(map(np.stack, zip(*rows, strict=True)))
    result = implicit_orientation_pd.step(**inputs)
    fields = ("qpos", "qacc_smooth", "actuator_force", "qfrc_actuator", "qfrc_actuator", "qacc_smooth", "qacc_smooth")
    for actual, reference, field in zip(result[:-1], expected[:-1], fields, strict=True):
        assert actual.dtype == inputs["mass_response"].dtype
        _reference_compare(actual, reference, field)
    np.testing.assert_array_equal(result.valid, expected[-1], strict=True)
    np.testing.assert_array_equal(result.feedback[~result.valid], 0)
    for name, value in before.items():
        np.testing.assert_array_equal(inputs[name], value)
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv,nv", [(1, 2), (7, 5), (129, 6)])
def test_dense_batch(dtype, nenv, nv):
    inputs = _inputs(dtype, nenv, nv)
    inputs["enabled"][1::3, 1] = False
    inputs["kp"][2::3, 0] = 0
    inputs["kd"][::4, 2] = 0
    _check(inputs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("current_sign,target_sign", [(1, 1), (-1, 1), (1, -1), (-1, -1)])
def test_half_turn(dtype, current_sign, target_sign):
    inputs = _inputs(dtype)
    inputs["xquat"][:] = [current_sign, 0, 0, 0]
    inputs["target_xquat"][:] = target_sign * np.array([0, 1, -2, 2]) / 3
    _check(inputs, np.pi * np.array([-1, 2, -2]) / 3)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("angle", [0.0, 0.7, np.pi - 0.001, np.pi + 0.001])
def test_principal_world_rotation(dtype, angle):
    inputs = _inputs(dtype)
    inputs["xquat"][:] = [0, 1, 0, 0]
    inputs["target_xquat"][:] = [0, -np.cos(angle / 2), -np.sin(angle / 2), 0]
    _check(inputs, np.array([0, 0, angle if angle <= np.pi else angle - 2 * np.pi]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("key", ["xquat", "target_xquat"])
def test_quaternion_sign(dtype, key):
    inputs = _inputs(dtype, 7)
    base = _check(inputs)
    inputs[key] *= -1
    flipped = _check(inputs)
    for original, actual in zip(base, flipped, strict=True):
        np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_common_world_rotation(dtype):
    inputs = _inputs(dtype, 7, 4)
    inputs["kp"][:] = 2
    inputs["kd"][:] = 0.5
    base = _check(inputs)
    rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=dtype)
    for key in ("xquat", "target_xquat"):
        for quat in inputs[key]:
            rotated = np.empty(4)
            mujoco.mju_mulQuat(rotated, np.full(4, 0.5), quat.astype(float))
            quat[:] = rotated
    inputs["jacr"] = inputs["jacr"] @ rotation.T
    inputs["target_omega"] = inputs["target_omega"] @ rotation.T
    result = _check(inputs)
    _reference_compare(result.error, base.error.astype(float) @ rotation.T, "qpos")
    _reference_compare(result.feedback, base.feedback.astype(float) @ rotation.T, "actuator_force")
    _reference_compare(result.qfrc_actuator, base.qfrc_actuator.astype(float), "qfrc_actuator")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("sign", [-1, 1])
def test_clipped_joint_response(dtype, sign):
    inputs = _inputs(dtype)
    inputs["jacr"][:] = [[1, 2, 0], [0, 1, 0], [1, 0, 1]]
    inputs["mass_response"][:] = [[2, 1, 0], [1, 2, 0], [0, 0, 1]]
    inputs["kp"][:] = 0
    inputs["kd"][:] = [0, 1, 0]
    inputs["timestep"][:] = 0.25
    inputs["qvel"][:] = 0
    inputs["target_omega"][:] = [0, 9 * sign, 0]
    inputs["force_min"][:] = [-1, -3, 1]
    inputs["force_max"][:] = [1, 3, 2]
    result = _check(inputs)
    _reference_compare(result.unlimited_force, sign * np.array([[4., 2., 0.]]), "qfrc_actuator")
    _reference_compare(result.qacc, sign * np.array([[4., 5., 0.]]), "qacc_smooth")
    _reference_compare(result.angular_acceleration, sign * np.array([[4., 13., 0.]]), "qacc_smooth")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["disabled", "immobile", "zero_gain"])
def test_no_drive(dtype, mode):
    inputs = _inputs(dtype)
    inputs["force_min"][:] = 1
    inputs["force_max"][:] = 2
    if mode == "disabled":
        inputs["enabled"][:] = False
    elif mode == "immobile":
        inputs["mass_response"][:] = 0
    else:
        inputs["kp"][:] = inputs["kd"][:] = 0
    result = _check(inputs)
    for value in result[2:]:
        np.testing.assert_array_equal(value, np.zeros_like(value))


def _frames(case):
    nenv, nv = {"single": (1, 2), "tail": (129, 6), "dynamic": (129, 5)}.get(case, (7, 3))
    inputs = _inputs(np.float32, nenv, nv)
    if case.startswith("half"):
        inputs["xquat"][:] = [1 if case[-2] == "+" else -1, 0, 0, 0]
        inputs["target_xquat"][:] = np.array([0, 1, -2, 2]) / (3 if case[-1] == "+" else -3)
    elif case in ("before", "after"):
        angle = np.pi + (0.001 if case == "after" else -0.001)
        inputs["xquat"][:] = [0, 1, 0, 0]
        inputs["target_xquat"][:] = [0, -np.cos(angle / 2), -np.sin(angle / 2), 0]
    elif case == "same":
        inputs["target_xquat"][:] = -inputs["xquat"]
    elif case in ("lower", "upper"):
        inputs["jacr"][:] = [[1, 2, 0], [0, 1, 0], [1, 0, 1]]
        inputs["mass_response"][:] = [[2, 1, 0], [1, 2, 0], [0, 0, 1]]
        inputs.update(kp=0, kd=[0, 1, 0], timestep=0.25, force_min=[-1, -3, 1], force_max=[1, 3, 2],
                      target_omega=[0, 9 if case == "upper" else -9, 0])
        inputs["qvel"].fill(0)
    elif case == "disabled":
        inputs["enabled"][::2] = False
        inputs["enabled"][1::2, 1] = False
        inputs.update(force_min=1, force_max=2)
    elif case == "immobile":
        inputs["mass_response"][::2] = 0
        inputs["jacr"][1::2, :, 2] = 0
        inputs.update(force_min=-2, force_max=-1)
    elif case == "rotate":
        inputs.update(kp=2, kd=0.5)
        yield inputs
        for key in ("xquat", "target_xquat"):
            real, first, second, third = inputs[key].T
            inputs[key] = np.stack([real - first - second - third, real + first - second + third,
                                    real + first + second - third, real - first + second + third], axis=1) / 2
        for key in ("jacr", "target_omega"):
            inputs[key] = inputs[key][..., [2, 0, 1]]
    elif case == "dynamic":
        yield inputs
        inputs["target_xquat"][-1] = inputs["xquat"][0]
        yield inputs
        inputs["jacr"][-1] = inputs["jacr"][0]
        yield inputs
        inputs["mass_response"][-1] *= 2
    elif case == "tail":
        inputs["enabled"][1::3, 1] = False
        inputs["kp"][2::3, 0] = 0
        inputs["kd"][::4, 2] = 0
    yield inputs


def _compare(name, actual, expected):
    assert actual.dtype == expected.dtype == np.float32 and actual.shape == expected.shape
    reference = expected.astype(np.float64)
    ratio = abs(actual - reference) / (LIMIT * (1 + abs(reference)))
    index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
    assert ratio[index] <= 1, (name, index, actual[index], expected[index], ratio[index])
    np.testing.assert_array_equal(actual[expected == 0], 0)


def _run(case, compiled=None):
    from neuron_sim.actuation.pd.implicit_orientation_pd import kernel as drive

    kernel = previous = None
    for frame, inputs in enumerate(_frames(case)):
        expected = numpy_ref.step(**inputs)
        data = drive.bind(**inputs)
        if kernel is None:
            kernel = drive.build(nv=data.qvel.shape[1])
        actual = kernel.simulate(data) if compiled is None else compiled(kernel, data, frame)
        for name in expected._fields[:-1]:
            _compare(name, getattr(actual, name), getattr(expected, name))
        np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
        np.testing.assert_array_equal(actual.bad_env, np.zeros(data.nenv, bool), strict=True)
        if case.startswith("half"):
            np.testing.assert_allclose(actual.error[0], np.pi * np.array([-1, 2, -2]) / 3, rtol=LIMIT, atol=LIMIT)
        if case in ("upper", "lower"):
            sign = 1 if case == "upper" else -1
            for name, vector in (("unlimited_force", [4, 2, 0]), ("qfrc_actuator", [1, 2, 0]), ("qacc", [4, 5, 0])):
                np.testing.assert_allclose(getattr(actual, name)[0], sign * np.array(vector), rtol=LIMIT, atol=LIMIT)
        if case == "dynamic" and frame:
            for name in kernel.writes:
                np.testing.assert_array_equal(getattr(actual, name)[:-1], getattr(previous, name)[:-1])
            assert not np.array_equal(previous.feedback[-1], actual.feedback[-1])
        if case == "rotate" and frame:
            for name in ("error", "feedback", "angular_acceleration"):
                _compare(name, getattr(actual, name), getattr(previous, name)[:, [2, 0, 1]])
            _compare("qfrc_actuator", actual.qfrc_actuator, previous.qfrc_actuator)
        previous = actual


@pytest.mark.simulator
@pytest.mark.parametrize("case", CASES)
def test_level1(case):
    _run(case)


@pytest.mark.compiled
@pytest.mark.parametrize("case", CASES)
def test_level2(case, tmp_path):

    def compiled(kernel, data, frame):
        values = _compiled(kernel, data, tmp_path / str(frame))
        assert all(np.isfinite(value).all() for value in values)
        return data.replace(**dict(zip(kernel.writes, values, strict=True)))

    _run(case, compiled)
