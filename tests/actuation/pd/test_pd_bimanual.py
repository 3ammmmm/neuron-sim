"""Block equations, virtual work and closed forms for bimanual feedback, then dynamic two-endpoint tasks on both
simulator paths."""

from itertools import count
from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.actuation.pd.pd_bimanual import reference as pd_bimanual
from neuron_sim.actuation.pd.pd_bimanual import reference as numpy_ref


def _check(actual, reference, field="actuator_force"):
    expected = np.asarray(reference, dtype=float)
    assert actual.shape == expected.shape
    if actual.dtype == np.float32:
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(expected))
        ratio = np.max(abs(actual.astype(float) - expected) / bound)
        assert ratio <= 1, (field, ratio)
    else:
        segment = {"qvel": "integrate_euler", "qpos": "integrate_euler", "qacc_smooth": "solve_m"}
        testing.assert_fields({field: actual}, {field: expected}, segment.get(field, "actuation"))


def _inputs(dtype, nenv):
    rng = np.random.default_rng(90)

    def sample(*shape):
        return rng.uniform(-0.4, 0.4, (nenv, *shape)).astype(dtype)

    def quat():
        value = sample(2, 4)
        value[..., 0] += 1
        return value / np.linalg.norm(value, axis=-1, keepdims=True)

    factor = sample(5, 5)
    return dict(xpos=sample(2, 3), xquat=quat(), jac=sample(2, 5, 6), offset=sample(2, 3), qvel=sample(5),
                mass_response=factor @ factor.swapaxes(1, 2) + np.eye(5, dtype=dtype), target_xpos=sample(2, 3),
                target_xquat=quat(), target_vel=sample(2, 6), kp=1 + sample(2, 6), kd=1 + sample(2, 6),
                timestep=0.1 + sample() / 8, enabled=np.ones((nenv, 2), bool), weight=1 + sample(2),
                endpoint_enabled=np.ones((nenv, 2), bool), force_min=sample(2, 6) - 0.5, force_max=sample(2, 6) + 0.5)


def _dense(xpos, xquat, jac, offset, qvel, mass_response, target_xpos, target_xquat, target_vel, kp, kd,
           timestep, enabled, weight, endpoint_enabled, force_min, force_max):
    errors = np.empty((2, 6))
    shift = np.eye(12)
    for side in range(2):
        current, goal = xquat[side], target_xquat[side]
        current = current / np.linalg.norm(current)
        goal = goal / np.linalg.norm(goal)
        frame, desired, local = np.empty(9), np.empty(9), np.empty(3)
        mujoco.mju_quat2Mat(frame, current)
        mujoco.mju_quat2Mat(desired, goal)
        mujoco.mju_subQuat(local, goal, current)
        arm = frame.reshape(3, 3) @ offset[side]
        errors[side, :3] = target_xpos[side] + desired.reshape(3, 3) @ offset[side] - xpos[side] - arm
        errors[side, 3:] = frame.reshape(3, 3) @ local
        start = 6 * side
        shift[start:start + 3, start + 3:start + 6] = np.cross(np.eye(3), arm).T
    mixing = [[0.5, 0.5], [-1, 1]] if endpoint_enabled.all() else [endpoint_enabled, [0, 0]]
    transform = np.kron(mixing, np.eye(6))
    pullback = shift.T @ transform.T
    rows = pullback.T @ np.vstack((jac[0].T, jac[1].T))
    response = rows @ mass_response @ rows.T
    error = transform @ errors.ravel()
    gain = np.repeat(weight * enabled, 6)
    valid = (gain > 0) & (np.diag(response) > 0) & ((kp + kd).ravel() > 0)
    gain *= valid
    bias = gain * (kp.ravel() * error + kd.ravel() * (transform @ target_vel.ravel()))
    slope = np.diag(gain * (kd + timestep * kp).ravel())
    system = np.block([[np.eye(qvel.size), -timestep * mass_response @ rows.T], [slope @ rows, np.eye(12)]])
    raw = np.linalg.solve(system, np.r_[qvel, bias])[qvel.size:]
    force = np.where(valid, np.clip(raw, force_min.ravel(), force_max.ravel()), 0)
    loads = (pullback @ force).reshape(2, 6)
    submitted = jac[0] @ loads[0] + jac[1] @ loads[1]
    qacc = mass_response @ submitted
    end = qvel + timestep * qacc
    return (error.reshape(2, 6), rows.reshape(2, 6, -1).swapaxes(1, 2), (rows @ qvel).reshape(2, 6), response,
            raw.reshape(2, 6), force.reshape(2, 6), loads, submitted, qacc, end, (rows @ end).reshape(2, 6),
            valid.reshape(2, 6))


def _verify(inputs):
    dtype = inputs["qvel"].dtype
    references = [_dense(**{key: value[index].astype(float) for key, value in inputs.items()})
                  for index in range(len(inputs["qvel"]))]
    result = pd_bimanual.step(**inputs)
    fields = ("qpos", "qvel", "qvel", "qacc_smooth", "actuator_force", "actuator_force", "actuator_force",
              "qfrc_actuator", "qacc_smooth", "qvel", "qvel")
    for actual, expected, field in zip(result[:-1], list(zip(*references, strict=True))[:-1], fields, strict=True):
        assert actual.dtype == dtype
        _check(actual, expected, field)
    np.testing.assert_array_equal(result.valid, [ref[-1] for ref in references])
    assert result.valid.dtype == bool
    for force in (result.unlimited_feedback, result.feedback):
        np.testing.assert_array_equal(force[~result.valid], 0)
    delta = np.random.default_rng(17).uniform(-0.5, 0.5, inputs["qvel"].shape).astype(dtype)
    work = np.sum(delta * result.qfrc_actuator, axis=1)
    for jac, force in ((inputs["jac"], result.endpoint_force), (result.jac, result.feedback)):
        displacements = np.einsum("envc,ev->enc", jac.astype(float), delta.astype(float))
        _check(work, np.sum(displacements * force, axis=(1, 2)))
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_shared_block(dtype, nenv):
    inputs = _inputs(dtype, nenv)
    inputs["weight"][2::7, 0] = 0
    inputs["enabled"][3::7, 1] = False
    inputs["endpoint_enabled"][4::7, 0] = False
    inputs["mass_response"][5::7] = 0
    inputs["kp"][6::7, :, 2] = inputs["kd"][6::7, :, 2] = 0
    result = _verify(inputs)
    assert np.any(result.response[:, :6, 6:] != 0)
    assert np.any(result.feedback != result.unlimited_feedback)
    np.testing.assert_array_equal(result.qvel[5::7], inputs["qvel"][5::7])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("side", [0, 1, None])
def test_disabled_endpoint(dtype, side):
    inputs = _inputs(dtype, 7)
    inputs["endpoint_enabled"][:, side] = False
    inputs["force_min"][:] = 0.05
    result = _verify(inputs)
    np.testing.assert_array_equal(result.endpoint_force[:, side], 0)
    assert not result.valid[:, 1].any()
    if side is None:
        np.testing.assert_array_equal(result.qvel, inputs["qvel"])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reference_exchange(dtype):
    inputs = _inputs(dtype, 7)
    original = _verify(inputs)
    for key in ("xpos", "xquat", "jac", "offset", "target_xpos", "target_xquat", "target_vel"):
        inputs[key] = inputs[key][:, ::-1]
    inputs["xquat"] *= -1
    lower, upper = inputs["force_min"], inputs["force_max"]
    lower[:, 1], upper[:, 1] = -upper[:, 1], -lower[:, 1]
    swapped = _verify(inputs)
    _check(swapped.feedback[:, 0], original.feedback[:, 0])
    _check(swapped.feedback[:, 1], -original.feedback[:, 1])
    _check(swapped.endpoint_force, original.endpoint_force[:, ::-1])
    _check(swapped.qvel, original.qvel, "qvel")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("relative", [False, True])
def test_pure_motion(dtype, relative):
    jac = np.zeros((1, 2, 2, 6), dtype=dtype)
    jac[0, :, :, 0] = np.eye(2)
    target = [[-1 if relative else 1, 0, 0], [1, 0, 0]]
    result = pd_bimanual.step(0, [1, 0, 0, 0], jac, [[0, 0]], np.eye(2, dtype=dtype)[None], target,
                              [1, 0, 0, 0], 0, 2, 1, 0.5, enabled=[not relative, relative])
    _check(result.feedback[0, :, 0], [0, 4 / 3] if relative else [4 / 3, 0])
    _check(result.qfrc_actuator[0], [-4 / 3, 4 / 3] if relative else [2 / 3, 2 / 3])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_offset_moment(dtype):
    """Unlimited speed solves v = (2 * (4 - v) - v / 2) / 2 before clipping."""
    jac = np.zeros((1, 2, 1, 6), dtype=dtype)
    jac[..., 5] = 1
    result = pd_bimanual.step(0, [1, 0, 0, 0], jac, [[0]], np.ones((1, 1, 1), dtype=dtype),
                              [[0, -2, 0], [0, 2, 0]], [1, 0, 0, 0], 0, 1, 0, 0.5,
                              offset=[[-1, 0, 0], [1, 0, 0]], force_max=0.5)
    _check(result.unlimited_feedback[0, :, 1], [0, 20 / 9])
    _check(result.unlimited_feedback[0, :, 5], [-8 / 9, 0])
    _check(result.endpoint_force[0, :, 1], [-0.5, 0.5])
    _check(result.endpoint_force[0, :, 5], [1 / 18, 1 / 18])
    _check(result.qvel, [[1 / 18]], "qvel")
    assert not result.valid[0, 1, 5]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("key", "value"), [("weight", -1), ("offset", np.nan), ("timestep", 0),
                                            ("force_min", 2), ("xquat", 0), ("enabled", 2)])
def test_invalid_input(dtype, key, value):
    inputs = _inputs(dtype, 1)
    inputs[key] = value
    with pytest.raises(ValueError):
        pd_bimanual.step(**inputs)


def _compare(actual, expected, name):
    reference = np.asarray(expected, dtype=np.float64)
    assert actual.shape == reference.shape and actual.dtype == np.float32
    assert np.isfinite(actual).all()
    ratio = abs(actual.astype(float) - reference) / (16 * np.finfo(np.float32).eps * (1 + abs(reference)))
    worst = np.unravel_index(ratio.argmax(), ratio.shape)
    assert ratio[worst] <= 1, (name, worst, ratio[worst], actual[worst], reference[worst])
    return float(ratio[worst])


def _compiled(inputs, folder):
    from neuron_sim.actuation.pd.pd_bimanual import kernel as pd_bimanual

    from tests.support import compiled

    data = pd_bimanual.bind(**inputs)
    kernel = pd_bimanual.build(nv=data.initial_qvel.shape[1])
    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        path = folder / str(batch)
        path.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert outputs[-1].dtype == np.int32 and np.isin(outputs[-1], (0, 1)).all()
        chunks.append(outputs)
    values = []
    for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
        host = getattr(data, name)
        value = np.concatenate(parts)[:data.nenv].reshape(host.shape)
        values.append(value.astype(bool) if name == "valid" else value)
    return pd_bimanual.BimanualResult(*values)


@pytest.fixture
def run(level, tmp_path, monkeypatch):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_bimanual import kernel as pd_bimanual

    launches = count()

    def check(inputs):
        if level == "nki":
            with _testing.simulator_only():
                result = pd_bimanual.step(**inputs)
        else:
            result = _compiled(inputs, tmp_path / str(next(launches)))
        reference = numpy_ref.step(**inputs)
        assert result._fields == reference._fields
        for name, actual, expected in zip(reference._fields[:-1], result[:-1], reference[:-1], strict=True):
            _compare(actual, expected, name)
        np.testing.assert_array_equal(result.valid, reference.valid, strict=True)
        for value in (result.unlimited_feedback, result.feedback):
            np.testing.assert_array_equal(value[~reference.valid].view(np.uint32), 0)
        return result

    return check


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
def test_shared_offset(run):
    inputs = _inputs(np.float32, 7)
    result = run(inputs)
    assert np.any(result.response[:, 6:, :6])
    expected = [_dense(**{key: value[index].astype(float) for key, value in inputs.items()}) for index in range(7)]
    for name, actual, values in zip(result._fields[:-1], result[:-1], list(zip(*expected, strict=True))[:-1],
                                    strict=True):
        _compare(actual, values, name)
    np.testing.assert_array_equal(result.valid, [row[-1] for row in expected])


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
def test_kernel_exchange(run):
    inputs = _inputs(np.float32, 7)
    before = run(inputs)
    for name in ("xpos", "xquat", "jac", "offset", "target_xpos", "target_xquat", "target_vel"):
        inputs[name] = inputs[name][:, ::-1]
    inputs["xquat"] *= -1
    lower, upper = inputs["force_min"], inputs["force_max"]
    lower[:, 1], upper[:, 1] = -upper[:, 1], -lower[:, 1]
    after = run(inputs)
    _compare(after.feedback[:, 1], -before.feedback[:, 1], "relative")
    _compare(after.endpoint_force, before.endpoint_force[:, ::-1], "exchange")
    _compare(after.qvel, before.qvel, "shared joints")


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
def test_relative_only(run):
    jac = np.zeros((1, 2, 2, 6), np.float32)
    jac[0, :, :, 0] = np.eye(2)
    mass = np.eye(2, dtype=np.float32)[None]
    result = run(dict(xpos=0, xquat=[1, 0, 0, 0], jac=jac, qvel=[[0, 0]], mass_response=mass,
                      target_xpos=[[-1, 0, 0], [1, 0, 0]], target_xquat=[1, 0, 0, 0], target_vel=0,
                      kp=2, kd=1, timestep=.5, enabled=[False, True]))
    assert result.valid.sum() == 1
    _compare(result.qfrc_actuator[0], [-4 / 3, 4 / 3], "opposed forces")


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
def test_clip_offset_moment(run):
    jac = np.zeros((1, 2, 1, 6), np.float32)
    jac[..., 5] = 1
    result = run(dict(xpos=0, xquat=[1, 0, 0, 0], jac=jac, qvel=[[0]], mass_response=np.ones((1, 1, 1), np.float32),
                      target_xpos=[[0, -2, 0], [0, 2, 0]], target_xquat=[1, 0, 0, 0], target_vel=0,
                      kp=1, kd=0, timestep=.5, offset=[[-1, 0, 0], [1, 0, 0]], force_max=.5))
    _compare(result.unlimited_feedback[0, :, 1], [0, 20 / 9], "unlimited")
    np.testing.assert_array_equal(result.endpoint_force[0, :, 1], [-.5, .5])
    _compare(result.endpoint_force[0, :, 5], [1 / 18, 1 / 18], "moment")
    _compare(result.qvel, [[1 / 18]], "submitted speed")


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
def test_endpoint_masks(run):
    inputs = _inputs(np.float32, 7)
    sides = inputs["endpoint_enabled"]
    sides[::2, 0] = False
    sides[1::2, 1] = False
    sides[-1] = False
    inputs["force_min"][:] = .05
    result = run(inputs)
    assert not result.valid[:, 1].any()
    np.testing.assert_array_equal(result.endpoint_force[~sides], 0)
    np.testing.assert_array_equal(result.qvel[-1], inputs["qvel"][-1])


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
def test_dynamic_tail(run):
    inputs = _inputs(np.float32, 129)
    inputs["weight"][2::7, 0] = 0
    inputs["enabled"][3::7, 1] = False
    inputs["endpoint_enabled"][4::7, 0] = False
    inputs["mass_response"][5::7] = 0
    inputs["kp"][6::7, :, 2] = inputs["kd"][6::7, :, 2] = 0
    inputs["force_min"][:] = .05
    result = run(inputs)
    assert not result.valid[-1, 0].any() and result.valid[-1, 1].all()
    np.testing.assert_array_equal(result.qvel[5::7], inputs["qvel"][5::7])
    np.testing.assert_array_equal(result.qfrc_actuator[5::7], 0)


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
def test_half_turn(run):
    inputs = _inputs(np.float32, 1)
    inputs["xquat"][:] = [1, 0, 0, 0]
    inputs["target_xquat"][:] = [[0, -.6, -.8, 0], [0, .6, .8, 0]]
    result = run(inputs)
    _compare(result.error[0, 0, 3:], np.pi * np.array([.6, .8, 0]), "half turn")
    np.testing.assert_array_equal(result.error[0, 1, 3:], 0)
