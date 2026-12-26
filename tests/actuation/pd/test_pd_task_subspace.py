"""Reduced dense task equations with independent MuJoCo frame transport.

Compare the same runtime axis selections on both NKI execution paths.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.actuation.pd.pd_task_subspace import reference as pd_task_subspace
from neuron_sim.actuation.pd.pd_task_subspace import reference as numpy_ref


def _inputs(dtype, nenv=1, nv=5):
    rng = np.random.default_rng(16048)

    def sample(*shape):
        return rng.uniform(-0.4, 0.4, (nenv, *shape)).astype(dtype)

    def uniform_quat():
        normal = rng.standard_normal((nenv, 4))
        return (normal / np.linalg.norm(normal, axis=1, keepdims=True)).astype(dtype)

    factor = sample(nv, nv)
    return dict(xpos=sample(3), xquat=uniform_quat(), jac=sample(nv, 6), qvel=sample(nv),
                mass_response=factor @ factor.swapaxes(1, 2) + np.eye(nv, dtype=dtype),
                target_xpos=sample(3), target_xquat=uniform_quat(), target_vel=sample(6),
                task_xquat=uniform_quat(), active=sample(6) > -0.1, kp=0.8 + sample(6), kd=1 + sample(6),
                timestep=0.15 + sample() / 4, force_min=sample(6) - 0.5, force_max=sample(6) + 0.5)


def _matrix(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _dense(xpos, xquat, jac, qvel, mass_response, target_xpos, target_xquat, target_vel,
           task_xquat, active, kp, kd, timestep, force_min, force_max):
    for quat in (xquat, target_xquat, task_xquat):
        mujoco.mju_normalize4(quat)
    local = np.empty(3)
    mujoco.mju_subQuat(local, target_xquat, xquat)
    world_error = np.r_[target_xpos - xpos, _matrix(xquat) @ local]
    axes = np.kron(np.eye(2), _matrix(task_xquat))[:, active]
    rows = axes.T @ jac.T
    mobility = rows @ mass_response @ rows.T
    speed = rows @ qvel
    error = np.zeros(6)
    velocity_error = np.zeros(6)
    projected = np.zeros_like(jac)
    response = np.zeros((6, 6))
    error[active] = axes.T @ world_error
    velocity_error[active] = axes.T @ target_vel - speed
    projected[:, active] = rows.T
    response[np.ix_(active, active)] = mobility
    valid = active & (kp + kd > 0) & (response.diagonal() > 0)
    feedback = np.zeros(6)
    force = np.zeros(6)
    if valid.any():
        slope = timestep * (kd[valid] + timestep * kp[valid])
        system = np.eye(valid.sum()) + np.diag(slope) @ response[np.ix_(valid, valid)]
        predicted_error = error[valid] - timestep * speed[valid[active]]
        rhs = kp[valid] * predicted_error + kd[valid] * velocity_error[valid]
        feedback[valid] = np.linalg.solve(system, rhs)
        force[valid] = np.clip(feedback[valid], force_min[valid], force_max[valid])
    qfrc = jac @ (axes @ force[active])
    qacc = mass_response @ qfrc
    return error, velocity_error, projected, response, feedback, force, qfrc, qacc, qvel + timestep * qacc, valid


def _compare(actual, expected, field):
    assert actual.shape == expected.shape
    if actual.dtype == np.float32:
        bound = 16 * np.finfo(np.float32).eps * (np.abs(expected) + 1)
        ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
        assert ratio <= 1, (field, ratio)
    else:
        segment = {"qpos": "integrate_euler", "qvel": "integrate_euler", "qacc_smooth": "solve_m"}
        testing.assert_fields({field: actual}, {field: expected}, segment.get(field, "actuation"))


def _reference_check(inputs):
    rows = [_dense(**{key: value[index].astype(bool if key == "active" else float)
                      for key, value in inputs.items()}) for index in range(len(inputs["qvel"]))]
    expected = tuple(map(np.stack, zip(*rows, strict=True)))
    result = pd_task_subspace.step(**inputs)
    fields = ("qpos", "qvel", "qvel", "qacc_smooth", "actuator_force", "actuator_force",
              "qfrc_actuator", "qacc_smooth", "qvel")
    for actual, reference, field in zip(result[:-1], expected[:-1], fields, strict=True):
        assert actual.dtype == inputs["mass_response"].dtype
        _compare(actual, reference, field)
    np.testing.assert_array_equal(result.valid, expected[-1], strict=True)
    for value in (result.feedback, result.task_force):
        np.testing.assert_array_equal(value[~result.valid], 0)
    free = ~inputs["active"]
    for value in (result.error, result.velocity_error, result.jac.swapaxes(1, 2), result.response):
        np.testing.assert_array_equal(value[free], 0)
    off = ~result.valid.any(axis=1)
    np.testing.assert_array_equal(result.qvel[off], inputs["qvel"][off])
    np.testing.assert_array_equal(result.qfrc_actuator[off], 0)
    np.testing.assert_array_equal(result.qacc[off], 0)
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv,nv", [(1, 2), (7, 6), (129, 8)])
def test_uniform_frames(dtype, nenv, nv):
    inputs = _inputs(dtype, nenv, nv)
    inputs["active"][0] = [True, False, True, False, True, False]
    if nenv > 1:
        inputs["active"][1] = False
        inputs["active"][2] = True
    _reference_check(inputs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_switch_axes_each_step(dtype):
    inputs = _inputs(dtype, 7)
    for mask in ([1, 0, 0, 0, 1, 0], False, [0, 1, 1, 1, 0, 1], True):
        inputs["active"][:] = mask
        inputs["qvel"] = _reference_check(inputs).qvel
        inputs["task_xquat"] = np.roll(inputs["task_xquat"], 1, axis=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_world_rotation_preserves_joint_force(dtype):
    inputs = _inputs(dtype, 7)
    reference = _reference_check(inputs).qfrc_actuator.astype(float)
    rotations = np.random.default_rng(1616).standard_normal((7, 4))
    for index, quat in enumerate(rotations):
        mujoco.mju_normalize4(quat)
        rotation = _matrix(quat)
        twist = np.kron(np.eye(2), rotation)
        for key in ("xpos", "target_xpos"):
            inputs[key][index] = rotation @ inputs[key][index]
        inputs["jac"][index] = inputs["jac"][index] @ twist.T
        inputs["target_vel"][index] = twist @ inputs["target_vel"][index]
        for key in ("xquat", "target_xquat", "task_xquat"):
            rotated = np.empty(4)
            mujoco.mju_mulQuat(rotated, quat, inputs[key][index].astype(float))
            inputs[key][index] = rotated
    _compare(_reference_check(inputs).qfrc_actuator, reference, "qfrc_actuator")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mixed_invalid_axes(dtype):
    inputs = _inputs(dtype, 7, 6)
    inputs["active"][:] = [1, 1, 1, 0, 1, 1]
    inputs["task_xquat"][:] = [1, 0, 0, 0]
    inputs["jac"][:] = np.eye(6)
    inputs["mass_response"][:, 1, :] = inputs["mass_response"][:, :, 1] = 0
    inputs["kp"][:, 2] = inputs["kd"][:, 2] = 0
    inputs["force_min"][:, 1:4] = 0.05
    result = _reference_check(inputs)
    np.testing.assert_array_equal(result.qfrc_actuator[:, 1:4], 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["off", "immobile", "gainless"])
def test_no_drive_with_positive_lower_limit(dtype, mode):
    inputs = _inputs(dtype, 7)
    inputs["active"][:] = mode != "off"
    if mode == "immobile":
        inputs["mass_response"][:] = 0
    if mode == "gainless":
        inputs["kp"][:] = inputs["kd"][:] = 0
    inputs["force_min"][:] = 0.1
    inputs["force_max"][:] = 1
    assert not _reference_check(inputs).valid.any()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("rotated", [False, True])
def test_only_free_errors(dtype, rotated):
    inputs = _inputs(dtype, 1, 6)
    inputs["task_xquat"][:] = [0.5] * 4 if rotated else [1, 0, 0, 0]
    inputs["active"][:] = [1, 0, 1, 1, 0, 1]
    free = np.eye(3)[2 if rotated else 1]
    inputs["jac"][:] = np.eye(6)
    inputs["xpos"][:] = 0
    inputs["target_xpos"][:] = free
    inputs["xquat"][:] = [1, 0, 0, 0]
    inputs["target_xquat"][:] = np.r_[0.8, 0.6 * free]
    inputs["qvel"][:] = np.r_[free, -free]
    inputs["target_vel"][:] = -inputs["qvel"]
    result = _reference_check(inputs)
    np.testing.assert_array_equal(result.feedback, 0)
    np.testing.assert_array_equal(result.qvel, inputs["qvel"])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("limit", [0.25, np.inf])
def test_coupled_axes_free_motion(dtype, limit):
    result = pd_task_subspace.step(
        0, [1, 0, 0, 0], np.array([[[1, 3, 0, 0, 0, -1]]]), [[0]], np.ones((1, 1, 1), dtype),
        [2, 0, 0], [1, 0, 0, 0], 0, [1, 0, 0, 0], [1, 0, 0, 0, 0, 1], 1, 0, 1,
        force_max=[limit, 0, 0, 0, 0, np.inf])
    _compare(result.feedback, np.array([[4 / 3, 0, 0, 0, 0, 2 / 3]]), "actuator_force")
    _compare(result.qfrc_actuator, np.array([[min(limit, 4 / 3) - 2 / 3]]), "qfrc_actuator")
    np.testing.assert_array_equal(result.response[0, 0, 5], -1)


def _case(name):
    if name == "coupled":
        return dict(xpos=0, xquat=[1, 0, 0, 0], jac=[[[1, 3, 0, 0, 0, -1]]], qvel=[[0]],
                    mass_response=np.ones((1, 1, 1), np.float32), target_xpos=[2, 0, 0],
                    target_xquat=[1, 0, 0, 0], target_vel=0, task_xquat=[1, 0, 0, 0],
                    active=[1, 0, 0, 0, 0, 1], kp=1, kd=0, timestep=1, force_max=[.25, 0, 0, 0, 0, np.inf])
    if name == "dynamic":
        values = _inputs(np.float32, 129, 5)
        values["active"][:] = (np.arange(129)[:, None] >> np.arange(6)) & 1
        values["active"][-1] = True
        return values
    values = _inputs(np.float32, 7, 6)
    if name == "off":
        values.update(active=False, force_min=.1, force_max=1.)
    elif name == "invalid":
        values.update(active=True, task_xquat=[1, 0, 0, 0], force_min=.05, force_max=1.)
        values["jac"][:] = np.eye(6)
        values["mass_response"][:, 1, :] = values["mass_response"][:, :, 1] = 0
        values["kp"][:, 2] = values["kd"][:, 2] = 0
    elif name == "free":
        values.update(task_xquat=[.5] * 4, active=[1, 0, 1, 1, 0, 1], xpos=0, xquat=[1, 0, 0, 0],
                      target_xpos=[0, 0, 3], target_xquat=[.8, 0, 0, .6], target_vel=[0, 0, -2, 0, 0, 2])
        values["jac"][:] = np.eye(6)
        values["qvel"][:] = [0, 0, 1, 0, 0, -1]
    elif name == "rotated":
        values.update(active=True, xquat=[1, 0, 0, 0])
        values["target_xquat"][:4] = [[0, -.6, .8, 0], [0, .6, -.8, 0], [0, -.8, .6, 0], [-1, 0, 0, 0]]
    return values


def _compiled(program, data, directory):
    from neuron_sim.actuation.pd.pd_task_subspace import kernel
    from tests.support import compiled

    compiler = compiled.fresh()
    batches = []
    for index, args in enumerate(program.batches(data)):
        folder = directory / str(index)
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        assert outputs[-1].dtype == np.int32
        batches.append(outputs)
    result = []
    for name, chunks in zip(program.writes, zip(*batches, strict=True), strict=True):
        shape = getattr(data, name).shape[1:]
        result.append(np.concatenate(chunks).reshape(-1, *shape)[:data.nenv])
    return kernel.SubspaceResult(*result)


def _check(actual, reference, data):
    from neuron_sim.actuation.pd.pd_task_subspace import kernel

    worst = (0., "", 0)
    np.testing.assert_array_equal(actual.valid, reference.valid)
    for name in kernel.BINDING.writes[:-1]:
        got, want = getattr(actual, name), getattr(reference, name)
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        bound = 16 * np.finfo(np.float32).eps * (abs(want.astype(np.float64)) + 1)
        ratio = abs(got.astype(np.float64) - want) / bound
        location = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, location, got[location], want[location], ratio.max())
        worst = max(worst, (float(ratio.max()), name, int(location[0])))
    free = ~data.active
    for field in (actual.error, actual.velocity_error, actual.jac.swapaxes(1, 2), actual.response,
                  actual.response.swapaxes(1, 2)):
        np.testing.assert_array_equal(field[free], 0)
    for field in (actual.feedback, actual.task_force):
        np.testing.assert_array_equal(field[~reference.valid], 0)
    off = ~reference.valid.any(axis=1)
    np.testing.assert_array_equal(actual.qvel[off], data.initial_qvel[off])
    np.testing.assert_array_equal(actual.qfrc_actuator[off], 0)
    np.testing.assert_array_equal(actual.qacc[off], 0)


@pytest.mark.parametrize("device", [pytest.param("nki", marks=pytest.mark.simulator),
                                    pytest.param("trn2", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("name", ["dynamic", "off", "free", "rotated", "coupled", "invalid"])
def test_subspace(name, device, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_task_subspace import kernel

    values = _case(name)
    expected = numpy_ref.step(**values)
    nv = values["mass_response"].shape[1]
    if device == "nki":
        with _testing.simulator_only():
            data = kernel.bind(**values)
            program = kernel.build(nv=nv)
            actual = program.simulate(data)
    else:
        data = kernel.bind(**values)
        program = kernel.build(nv=nv)
        actual = _compiled(program, data, tmp_path)
    assert program.sbuf_peak <= _conv.CAPACITY
    _check(actual, expected, data)
    if name == "free":
        np.testing.assert_array_equal(actual.feedback, 0)
        np.testing.assert_array_equal(actual.qvel, data.initial_qvel)
    if name == "coupled":
        np.testing.assert_array_equal(actual.task_force[:, 0], .25)
        closed = np.array([4 / 3, 2 / 3, .25 - 2 / 3])
        measured = np.r_[actual.feedback[0, [0, 5]], actual.qfrc_actuator[0, 0]]
        assert np.all(abs(measured - closed) <= 16 * np.finfo(np.float32).eps * (abs(closed) + 1))


@pytest.mark.simulator
def test_nki_switch_same_build():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_task_subspace import kernel

    values = _inputs(np.float32, 129, 5)
    program = kernel.build(nv=5, G=2)
    for mask in (values["active"], ~values["active"]):
        values["active"] = mask
        with _testing.simulator_only():
            data = kernel.bind(**values)
            result = program.simulate(data)
        _check(result, numpy_ref.step(**values), data)


@pytest.mark.simulator
def test_nki_step_unbounded():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_task_subspace import kernel

    values = _inputs(np.float32, 7, 3)
    del values["force_min"], values["force_max"]
    with _testing.simulator_only():
        result = kernel.step(**values)
    _check(result, numpy_ref.step(**values), kernel.bind(**values))
    np.testing.assert_array_equal(result.feedback, result.task_force)
