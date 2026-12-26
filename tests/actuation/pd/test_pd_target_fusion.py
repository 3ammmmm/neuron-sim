from pathlib import Path

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.actuation.pd.pd_target_fusion import reference as pd_target_fusion
from neuron_sim.actuation.pd.task_position_pd import reference as task_position_pd
from neuron_sim.actuation.pd.pd_target_fusion import reference as numpy_ref


def _compare(actual, expected, field):
    assert actual.shape == expected.shape
    if actual.dtype == np.float32:
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(expected))
        ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
        assert ratio <= 1, (field, ratio)
    else:
        segment = {"qpos": "integrate_euler", "qvel": "integrate_euler", "qacc_smooth": "solve_m"}
        testing.assert_fields({field: actual}, {field: expected}, segment.get(field, "actuation"))


def _reference_inputs(dtype, nenv=1, count=3):
    rng = np.random.default_rng(56)

    def sample(*shape):
        return rng.uniform(-0.5, 0.5, (nenv, *shape)).astype(dtype)

    basis = sample(4, 4)
    factors = sample(count, 3, 3)
    return dict(xpos=sample(3), jacp=sample(4, 3), qvel=sample(4),
                mass_response=basis @ basis.swapaxes(1, 2) + np.eye(4, dtype=dtype),
                target_xpos=sample(count, 3), target_vel=sample(count, 3), kp=2 + sample(count),
                kd=1 + sample(count), timestep=0.2 + sample() / 4,
                confidence=factors @ factors.swapaxes(2, 3), enabled=np.ones((nenv, count), bool),
                force_min=sample(4) / 4 - 0.15, force_max=sample(4) / 4 + 0.15)


def _stacked(xpos, jacp, qvel, mass_response, target_xpos, target_vel, kp, kd, timestep,
             confidence, enabled, force_min, force_max):
    count, nv = len(kp), len(qvel)
    rows = np.tile(jacp.T, (count, 1))
    mobile = np.diag(jacp.T @ mass_response @ jacp) > 0
    weights = np.zeros((3 * count, 3 * count))
    for index in range(count):
        block = slice(3 * index, 3 * index + 3)
        if enabled[index]:
            weights[block, block] = np.diag(mobile) @ confidence[index] @ np.diag(mobile)
    error = target_xpos - xpos
    bias = weights @ (kp[:, None] * error + kd[:, None] * target_vel).ravel()
    damping = weights @ np.diag(np.repeat(kd + timestep * kp, 3))
    system = np.block([[np.eye(nv), -timestep * mass_response @ rows.T],
                       [damping @ rows, np.eye(3 * count)]])
    forces = np.linalg.solve(system, np.concatenate((qvel, bias)))[nv:]
    raw = rows.T @ forces
    submitted = np.minimum(force_max, np.maximum(raw, force_min))
    submitted[(np.diag(mass_response) == 0) | ~np.any(damping @ rows, axis=0)] = 0
    qacc = mass_response @ submitted
    end = qvel + timestep * qacc
    velocity = jacp.T @ end
    feedback = bias - damping @ rows @ end
    return (forces.reshape(count, 3), raw, submitted, qacc, end, velocity,
            error - timestep * velocity, feedback.reshape(count, 3))


def _reference_check(data):
    before = {key: value.copy() for key, value in data.items()}
    answers = [_stacked(**{key: value[index].astype(float) for key, value in data.items()})
               for index in range(len(data["qvel"]))]
    result = pd_target_fusion.step(**data)
    fields = ("actuator_force", "qfrc_actuator", "qfrc_actuator", "qacc_smooth",
              "qvel", "qvel", "qpos", "actuator_force")
    for actual, expected, field in zip(result, zip(*answers, strict=True), fields, strict=True):
        assert actual.dtype == data["mass_response"].dtype
        _compare(actual, np.stack(expected), field)
    for force in (result.unlimited_feedback, result.feedback):
        np.testing.assert_array_equal(force[~data["enabled"]], 0)
    for key in data:
        np.testing.assert_array_equal(data[key], before[key])
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mixed_batch(dtype):
    data = _reference_inputs(dtype, 129)
    data["enabled"][::3, 1] = False
    data["enabled"][::11] = False
    data["confidence"][1::3] = np.outer([1, -1, 0], [1, -1, 0])
    data["target_xpos"][:, 1] = -data["target_xpos"][:, 0]
    data["target_vel"][:, 2] = -data["target_vel"][:, 0]
    data["jacp"][::5, :, 2] = 0
    data["mass_response"][::7, 0] = 0
    data["mass_response"][::7, :, 0] = 0
    result = _reference_check(data)
    np.testing.assert_array_equal(result.qvel[::7, 0], data["qvel"][::7, 0])
    np.testing.assert_array_equal(result.feedback[1::3, :, 2], 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_single_source(dtype):
    data = _reference_inputs(dtype, 7, 1)
    data["confidence"][:] = np.diag([1, 0, 2])
    data["force_min"].fill(-np.inf)
    data["force_max"].fill(np.inf)
    result = _reference_check(data)
    diagonal = data["confidence"].diagonal(axis1=2, axis2=3)
    force, _, raw, qacc, _ = task_position_pd.step(
        data["xpos"][:, None], data["jacp"][:, None], data["qvel"], data["mass_response"],
        data["target_xpos"], data["target_vel"], diagonal * data["kp"][..., None],
        diagonal * data["kd"][..., None], data["timestep"])
    _compare(result.unlimited_feedback, force.astype(float), "actuator_force")
    _compare(result.qfrc_actuator, raw.astype(float), "qfrc_actuator")
    _compare(result.qacc, qacc.astype(float), "qacc_smooth")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_permutation(dtype):
    data = _reference_inputs(dtype, 7, 4)
    data["enabled"][::2, 0] = False
    first = _reference_check(data)
    order = [2, 0, 3, 1]
    for key in ("target_xpos", "target_vel", "kp", "kd", "confidence", "enabled"):
        data[key] = data[key][:, order]
    second = _reference_check(data)
    _compare(second.unlimited_feedback, first.unlimited_feedback[:, order].astype(float), "actuator_force")
    _compare(second.feedback, first.feedback[:, order].astype(float), "actuator_force")
    _compare(second.qvel, first.qvel.astype(float), "qvel")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_off_diagonal_rank_one(dtype):
    data = _reference_inputs(dtype, count=1)
    data["jacp"][:] = np.eye(4, 3)
    data["mass_response"][:] = np.eye(4)
    for key in ("xpos", "qvel", "target_vel", "kd"):
        data[key].fill(0)
    data["confidence"][:] = np.outer([1, -1, 0], [1, -1, 0])
    data["target_xpos"][:] = [1, 0, 3]
    data["kp"].fill(1)
    data["timestep"].fill(0.5)
    result = _reference_check(data)
    _compare(result.unlimited_force, np.array([[2, -2, 0, 0]]) / 3, "qfrc_actuator")
    data["target_xpos"][:] = [1, 1, 3]
    np.testing.assert_array_equal(_reference_check(data).unlimited_force, 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_conflict_and_withdrawal(dtype):
    data = _reference_inputs(dtype, count=2)
    data["qvel"].fill(0)
    data["xpos"].fill(0)
    data["confidence"][:] = np.eye(3)
    data["kp"].fill(2)
    data["kd"].fill(1)
    for key in ("target_xpos", "target_vel"):
        data[key][:, 1] = -data[key][:, 0]
    balanced = _reference_check(data)
    assert np.any(balanced.unlimited_feedback)
    np.testing.assert_array_equal(balanced.qacc, 0)
    data["enabled"][:, 0] = False
    moving = _reference_check(data)
    assert np.any(moving.qacc)
    data["qvel"] = moving.qvel
    data["xpos"] += data["timestep"][:, None] * moving.velocity
    data["enabled"].fill(False)
    data["force_min"].fill(1)
    data["force_max"].fill(2)
    released = _reference_check(data)
    np.testing.assert_array_equal(released.qvel, moving.qvel)
    np.testing.assert_array_equal(released.qfrc_actuator, 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_joint_limits(dtype):
    data = _reference_inputs(dtype)
    data["force_min"].fill(-0.001)
    data["force_max"].fill(0.001)
    result = _reference_check(data)
    assert np.any(result.unlimited_force > data["force_max"])
    assert np.any(result.unlimited_force < data["force_min"])
    assert np.any(result.feedback != result.unlimited_feedback)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_velocity_only_broadcast(dtype):
    data = _reference_inputs(dtype, 7)
    shared = dict(kp=0, kd=[1, 2, 1], confidence=np.eye(3), timestep=0.25,
                  target_vel=[[1, 0, 0], [-1, 0, 0], [0, 1, 0]], enabled=[True, True, False])
    for key, value in shared.items():
        data[key][:] = value
    expected = _reference_check(data)
    actual = pd_target_fusion.step(**(data | shared))
    for full, broadcast in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(full, broadcast, strict=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("zero", ["confidence", "gains", "mass_response", "jacp"])
def test_no_drive(dtype, zero):
    data = _reference_inputs(dtype)
    for key in (("kp", "kd") if zero == "gains" else (zero,)):
        data[key].fill(0)
    data["force_max"].fill(-1)
    data["force_min"].fill(-2)
    result = _reference_check(data)
    np.testing.assert_array_equal(result.unlimited_feedback, 0)
    np.testing.assert_array_equal(result.qfrc_actuator, 0)
    np.testing.assert_array_equal(result.qvel, data["qvel"])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("key,value", [("confidence", np.diag([1, -1, 0])), ("confidence", np.triu(np.ones((3, 3)))),
                                       ("kp", -1), ("timestep", 0), ("force_max", -2), ("target_vel", np.nan)])
def test_invalid(dtype, key, value):
    data = _reference_inputs(dtype)
    data[key][:] = value
    with pytest.raises(ValueError):
        pd_target_fusion.step(**data)


CASES = ("mixed", "permuted", "conflict", "revoked", "last_only", "fixed", "pivot", "single")
SOURCE_FIELDS = ("target_xpos", "target_vel", "kp", "kd", "confidence", "enabled")


def _inputs(case):
    nenv = {"mixed": 129, "single": 1, "pivot": 1}.get(case, 7)
    nv, count = {"single": (1, 1), "pivot": (3, 1)}.get(case, (4, 3))
    rng = np.random.default_rng(156)

    def sample(*shape):
        return rng.uniform(-0.5, 0.5, (nenv, *shape)).astype(np.float32)

    basis, factors = sample(nv, nv), sample(count, 3, 3)
    data = dict(xpos=sample(3), jacp=sample(nv, 3), qvel=sample(nv),
                mass_response=basis @ basis.swapaxes(1, 2) + np.eye(nv, dtype=np.float32),
                target_xpos=sample(count, 3), target_vel=sample(count, 3), kp=2 + sample(count), kd=1 + sample(count),
                timestep=0.25 + sample() / 4, confidence=factors @ factors.swapaxes(2, 3),
                enabled=np.ones((nenv, count), bool), force_min=-0.08, force_max=0.12)
    if case == "mixed":
        data["enabled"][::2, 0] = False
        data["enabled"][::5, 1] = False
        data["enabled"][::9] = False
        data["enabled"][-1] = [False, False, True]
        data["jacp"][::7, :, 2] = 0
        data["confidence"][1::4, 1] = np.outer([1, -1, 0], [1, -1, 0])
    elif case == "permuted":
        data["enabled"][::2, 1] = False
        for name in SOURCE_FIELDS:
            data[name][1:4] = data[name][:1, [2, 0, 1]]
        for name in ("xpos", "jacp", "qvel", "mass_response", "timestep"):
            data[name][1:4] = data[name][0]
    elif case == "conflict":
        data["target_xpos"][:, 1] = -data["target_xpos"][:, 0]
        data["target_vel"][:, 1] = -data["target_vel"][:, 0]
        data["confidence"] = np.array([[1, 0.5, 0], [0.5, 1, -0.25], [0, -0.25, 1]], np.float32)
        data.update(force_min=-0.02, force_max=0.02)
    elif case == "revoked":
        data.update(enabled=False, force_min=1., force_max=2.)
    elif case == "last_only":
        data.update(enabled=[False, False, True], force_min=-np.inf, force_max=np.inf)
    elif case == "fixed":
        data["mass_response"][:, 0] = 0
        data["mass_response"][:, :, 0] = 0
        data["jacp"][:, 1:, 2] = 0
        data["kp"][0] = data["kd"][0] = 0
        data.update(force_min=0.1, force_max=0.3)
    elif case == "pivot":
        data.update(mass_response=np.array([[[1, 2, 0], [2, 5, 0], [0, 0, 1]]], np.float32),
                    jacp=np.eye(3, dtype=np.float32)[None], confidence=np.outer([1, -1, 0], [1, -1, 0]),
                    timestep=1., kp=1., kd=0., target_vel=0.)
    elif case == "single":
        data.update(xpos=0., jacp=np.array([[[1, 0, 0]]], np.float32), qvel=np.zeros((1, 1), np.float32),
                    mass_response=np.ones((1, 1, 1), np.float32), target_xpos=np.array([[[4, 0, 0]]], np.float32),
                    target_vel=0., kp=2., kd=1., timestep=1., confidence=np.eye(3), force_min=-1., force_max=1.)
    return data


def _check(case, inputs, actual):
    expected = numpy_ref.step(**inputs)
    maximum = 0.
    absolute = 0.
    for name, value, reference in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == reference.shape and value.dtype == reference.dtype == np.float32
        assert np.isfinite(value).all()
        error = np.abs(value.astype(float) - reference)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(reference.astype(float)))
        ratio = np.max(error / bound)
        assert ratio <= 1, (case, name, ratio)
        maximum, absolute = max(maximum, ratio), max(absolute, error.max())
    disabled = ~np.broadcast_to(inputs["enabled"], actual.feedback.shape[:2])
    for feedback in (actual.unlimited_feedback, actual.feedback):
        np.testing.assert_array_equal(feedback[disabled], 0)
    off = disabled.all(axis=1)
    for field in (actual.unlimited_force, actual.qfrc_actuator, actual.qacc):
        np.testing.assert_array_equal(field[off], 0)
    np.testing.assert_array_equal(actual.qvel[off], inputs["qvel"][off])
    if case == "permuted":
        for field in (actual.feedback, actual.unlimited_feedback, actual.end_error):
            np.testing.assert_array_equal(field[1], field[0, [2, 0, 1]])
        np.testing.assert_array_equal(actual.qvel[1], actual.qvel[0])
    elif case == "conflict":
        assert (actual.qfrc_actuator == -0.02).any() and (actual.qfrc_actuator == 0.02).any()
        assert not np.array_equal(actual.unlimited_feedback, actual.feedback)
    elif case in ("last_only", "mixed"):
        assert np.any(actual.unlimited_feedback[-1, -1] != 0) and np.any(actual.qacc[-1] != 0)
    elif case == "fixed":
        np.testing.assert_array_equal(actual.qfrc_actuator[:, 0], 0)
        np.testing.assert_array_equal(actual.qvel[:, 0], inputs["qvel"][:, 0])
        np.testing.assert_array_equal(actual.feedback[:, :, 2], 0)
        np.testing.assert_array_equal(actual.qfrc_actuator[0], 0)
    elif case == "single":
        np.testing.assert_array_equal(actual.unlimited_force, [[2]])
        np.testing.assert_array_equal(actual.qvel, [[1]])
        np.testing.assert_array_equal(actual.feedback, [[[5, 0, 0]]])


@pytest.mark.simulator
@pytest.mark.parametrize("case", CASES)
def test_nki(case):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_target_fusion import kernel as fusion

    inputs = _inputs(case)
    with _testing.simulator_only():
        actual = fusion.step(**inputs)
    _check(case, inputs, actual)


@pytest.mark.simulator
def test_nki_rebind():
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_target_fusion import kernel as fusion

    kernel = fusion.build(nv=4, nsource=3, G=2)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    inputs = _inputs("last_only")
    for enabled in ([False, False, True], False, [True, False, True]):
        inputs["enabled"] = enabled
        with _testing.simulator_only():
            state = kernel.simulate(fusion.bind(**inputs))
        _check("rebind", inputs, fusion.FusionResult(*(getattr(state, name) for name in kernel.writes)))


@pytest.mark.compiled
@pytest.mark.parametrize("case", CASES)
def test_trn2(case, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.pd.pd_target_fusion import kernel as fusion
    from tests.support import compiled

    compiler = compiled.fresh()
    inputs = _inputs(case)
    data = fusion.bind(**inputs)
    kernel = fusion.build(nv=data.qvel.shape[1], nsource=data.kp.shape[1])
    assert kernel.sbuf_peak <= _conv.CAPACITY
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        directory = tmp_path / str(index)
        directory.mkdir()
        neff, results = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(directory),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(results)
    fields = []
    for name, chunks in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        tail = getattr(data, name).shape[1:]
        fields.append(np.concatenate(chunks).reshape(-1, *tail)[:data.nenv])
    _check(case, inputs, fusion.FusionResult(*fields))
