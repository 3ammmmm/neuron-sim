"""Closed-form oscillator and independent generalized velocity references.

Compare each physical backend to the float32 modal feedback reference.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.actuation.pd.pd_modal_gain import reference as pd_modal_gain
from neuron_sim.actuation.pd.pd_modal_gain import reference as numpy_ref


def _compare(actual, expected, field="actuator_force"):
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    if actual.dtype == np.float32:
        bound = 16 * np.finfo(np.float32).eps * (np.abs(expected) + 1)
        ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
        assert ratio <= 1, (field, ratio)
    else:
        segment = {"qacc_smooth": "solve_m", "qvel": "integrate_euler", "qpos": "integrate_euler"}
        testing.assert_fields({field: actual}, {field: expected}, segment.get(field, "actuation"))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mass,ratio", [(0.5, 0), (4, 0.75), (8, 1.5)])
def test_single_mode(dtype, mass, ratio):
    result = pd_modal_gain.step(0.125, [[[2]]], [[0.25]], np.array([[[1 / mass]]], dtype=dtype),
                                0.5, -0.25, [[1]], 0.5, ratio, 0.125)
    inertia = mass / 4
    spring = inertia * np.pi**2
    damping = 2 * inertia * ratio * np.pi
    force = (spring * (0.375 - 0.125 * 0.5) - damping * 0.75) / (1 + 0.125 * (damping + 0.125 * spring) / inertia)
    _compare(result.effective_inertia, [[inertia]])
    _compare(result.kp, [[[spring]]])
    _compare(result.kd, [[[damping]]])
    _compare(result.feedback, [[force]])
    _compare(result.qacc, [[2 * force / mass]], "qacc_smooth")


def _inputs(dtype, nenv):
    rng = np.random.default_rng(53)

    def sample(*shape):
        return rng.uniform(-0.25, 0.25, (nenv, *shape)).astype(dtype)

    root = sample(4, 4)
    return dict(mass_response=root @ root.swapaxes(1, 2) + np.eye(4, dtype=dtype),
                jac=sample(4, 3) + np.eye(4, 3, dtype=dtype), qvel=sample(4), xpos=sample(3),
                target_xpos=sample(3), target_vel=sample(3), basis=sample(3, 2) + np.eye(3, 2, dtype=dtype),
                frequency_hz=0.5 + sample(2), damping_ratio=0.75 + sample(2), timestep=0.125 + sample() / 4,
                force_min=-0.5 + sample(4), force_max=0.5 + sample(4), enabled=sample(2) > -0.2)


def _dense(mass_response, jac, basis, qvel, xpos, target_xpos, target_vel, frequency_hz, damping_ratio,
           timestep, force_min, force_max, enabled):
    response = jac.T @ (mass_response @ jac)
    inertia = np.zeros(len(frequency_hz))
    spring = np.zeros_like(inertia)
    damping = np.zeros_like(inertia)
    kp = np.zeros_like(response)
    kd = np.zeros_like(response)
    driven = np.zeros(qvel.size, dtype=bool)
    for index, mode in enumerate(basis.T):
        acceleration = mode @ response @ mode
        if acceleration <= 0:
            continue
        inertia[index] = 1 / acceleration
        if not enabled[index] or frequency_hz[index] == 0:
            continue
        driven |= (jac @ mode) != 0
        omega = 2 * np.pi * frequency_hz[index]
        spring[index] = omega**2 / acceleration
        damping[index] = 2 * damping_ratio[index] * omega / acceleration
        kp += spring[index] * np.outer(mode, mode)
        kd += damping[index] * np.outer(mode, mode)
    system = np.eye(qvel.size) + timestep * mass_response @ jac @ (kd + timestep * kp) @ jac.T
    rhs = qvel + timestep * mass_response @ jac @ (kp @ (target_xpos - xpos) + kd @ target_vel)
    predicted = jac.T @ np.linalg.solve(system, rhs)
    error = target_xpos - (xpos + timestep * predicted)
    speed_error = target_vel - predicted
    feedback = kp @ error + kd @ speed_error
    modal = spring * (basis.T @ error) + damping * (basis.T @ speed_error)
    raw = jac @ feedback
    submitted = np.where(driven, np.minimum(force_max, np.maximum(force_min, raw)), 0)
    qacc = mass_response @ submitted
    end = qvel + timestep * qacc
    velocity = jac.T @ end
    return (response, inertia, kp, kd, modal, feedback, raw, submitted, qacc, end, velocity,
            xpos + timestep * velocity, spring > 0)


def _reference(inputs):
    rows = [_dense(**{key: value[row].astype(bool if key == "enabled" else float) for key, value in inputs.items()})
            for row in range(len(inputs["qvel"]))]
    return pd_modal_gain.ModalResult(*map(np.stack, zip(*rows, strict=True)))


def _reference_check(inputs):
    before = {key: value.copy() for key, value in inputs.items()}
    expected = _reference(inputs)
    result = pd_modal_gain.step(**inputs)
    fields = ("qacc_smooth", "qacc_smooth", "actuator_force", "actuator_force", "actuator_force", "actuator_force",
              "qfrc_actuator", "qfrc_actuator", "qacc_smooth", "qvel", "qvel", "qpos")
    for actual, reference, field in zip(result[:-1], expected[:-1], fields, strict=True):
        assert actual.dtype == inputs["mass_response"].dtype
        _compare(actual, reference, field)
    assert result.valid.dtype == bool
    np.testing.assert_array_equal(result.valid, expected[-1])
    np.testing.assert_array_equal(result.modal_force[~result.valid], 0)
    for key, value in before.items():
        np.testing.assert_array_equal(inputs[key], value)
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_dense_coupled(dtype, nenv):
    inputs = _inputs(dtype, nenv)
    result = _reference_check(inputs)
    if nenv == 129:
        assert np.any(result.unlimited_force > inputs["force_max"])
        assert np.any(result.unlimited_force < inputs["force_min"])
        assert np.any(result.kd[:, 0, 1] != 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_change_modal_coordinates(dtype):
    inputs = _inputs(dtype, 129)
    original = _reference(inputs)
    for key in ("frequency_hz", "damping_ratio", "enabled"):
        inputs[key] = inputs[key][:, ::-1]
    inputs["basis"] = inputs["basis"][:, :, ::-1] * np.array([-2, 0.5], dtype=dtype)
    changed = _reference_check(inputs)
    _compare(changed.kp, original.kp)
    _compare(changed.kd, original.kd)
    _compare(changed.qacc, original.qacc, "qacc_smooth")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rotate_task_frame(dtype):
    inputs = _inputs(dtype, 129)
    original = _reference(inputs)
    rotation = np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]], dtype=dtype)
    for key in ("xpos", "target_xpos", "target_vel", "jac"):
        inputs[key] = inputs[key] @ rotation.T
    inputs["basis"] = rotation @ inputs["basis"]
    rotated = _reference_check(inputs)
    _compare(rotated.kp, rotation @ original.kp @ rotation.T)
    _compare(rotated.kd, rotation @ original.kd @ rotation.T)
    _compare(rotated.qacc, original.qacc, "qacc_smooth")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_partial_and_total_loss(dtype):
    inputs = _inputs(dtype, 129)
    inputs["enabled"][:] = True
    inputs["basis"][::2] = [[1, 0], [1, 0], [0, 1]]
    inputs["jac"][::2] = [[1, -1, 0], [0, 0, 1], [0, 0, 0], [0, 0, 0]]
    inputs["mass_response"][1::2] = 0
    inputs["force_min"][:] = 0.125
    result = _reference_check(inputs)
    np.testing.assert_array_equal(result.valid[::2, 0], False)
    np.testing.assert_array_equal(result.valid[::2, 1], True)
    np.testing.assert_array_equal(result.effective_inertia[~result.valid], 0)
    np.testing.assert_array_equal(result.qfrc_actuator[1::2], 0)
    np.testing.assert_array_equal(result.qvel[1::2], inputs["qvel"][1::2])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_zero_gain_and_disabled(dtype):
    inputs = _inputs(dtype, 7)
    inputs["frequency_hz"][:, 0] = 0
    inputs["enabled"][:, 1] = False
    inputs["force_max"][:] = -0.125
    result = _reference_check(inputs)
    for value in (result.kp, result.kd, result.qfrc_actuator, result.qacc):
        np.testing.assert_array_equal(value, 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_limit_changes_both_accelerations(dtype):
    result = pd_modal_gain.step(0, [[[1], [0]]], [[0, 0]], np.array([[[1, 0.5], [0.5, 2]]], dtype=dtype),
                                1, 0, [[1]], 1, 1, 0.125, force_max=0.25)
    assert result.unlimited_force[0, 0] > 0.25
    np.testing.assert_array_equal(result.qfrc_actuator, [[0.25, 0]])
    np.testing.assert_array_equal(result.qacc, [[0.25, 0.125]])
    np.testing.assert_array_equal(result.xpos, [[0.25 * 0.125**2]])


def _kernel_check(outputs, expected):
    worst = (0., "", 0)
    for name, actual, target in zip(expected._fields, outputs, expected, strict=True):
        assert actual.shape == target.shape and actual.dtype == target.dtype
        if name == "valid":
            np.testing.assert_array_equal(actual, target)
            continue
        assert np.isfinite(actual).all()
        bound = 16 * np.finfo(np.float32).eps * (np.abs(target.astype(float)) + 1)
        ratio = np.abs(actual.astype(float) - target) / bound
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        worst = max(worst, (float(ratio[index]), name, int(index[0])))
        assert ratio[index] <= 1, (name, index, actual[index], target[index], ratio[index])
        if name in ("effective_inertia", "modal_force", "qfrc_actuator", "qacc", "kp", "kd"):
            np.testing.assert_array_equal(actual[target == 0], 0.)


@pytest.fixture
def run(backend, tmp_path):
    from neuron_sim.actuation.pd.pd_modal_gain import kernel as modal

    def compare(kernel, inputs, frame="first"):
        expected = numpy_ref.step(**inputs)
        with patch.object(numpy_ref, "step", side_effect=AssertionError("unexpected reference call")):
            data = modal.bind(**inputs)
            assert kernel.writes == expected._fields
            if backend == "nki":
                result = kernel.simulate(data)
                outputs = modal.ModalResult(*(getattr(result, name) for name in kernel.writes))
            else:
                from tests.support import compiled

                chunks = []
                for batch, args in enumerate(kernel.batches(data)):
                    folder = tmp_path / f"{frame}-{batch}"
                    folder.mkdir()
                    neff, tiles = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                        simulate_compiled=True)
                    assert Path(neff).stat().st_size > 0
                    compiled.instruction_counts(str(folder))
                    assert tiles[-1].dtype == np.int32 and np.isin(tiles[-1], [0, 1]).all()
                    chunks.append(tiles)
                fields = []
                for parts, target in zip(zip(*chunks, strict=True), expected, strict=True):
                    array = np.concatenate(parts).reshape(-1, *target.shape[1:])[:data.nenv]
                    fields.append(array.astype(bool) if target.dtype == bool else array)
                outputs = modal.ModalResult(*fields)
        _kernel_check(outputs, expected)
        return outputs

    return compare


@pytest.mark.parametrize("backend", [pytest.param("nki", marks=pytest.mark.simulator),
                                     pytest.param("trn2", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_coupled(run, nenv):
    from neuron_sim.actuation.pd.pd_modal_gain import kernel as modal

    inputs = _inputs(np.float32, nenv)
    result = run(modal.build(nv=4, ntask=3, nmode=2), inputs)
    assert np.any(inputs["mass_response"][:, 0, 1] != 0)
    if nenv == 129:
        for name, sign in (("force_min", -1), ("force_max", 1)):
            limited = sign * result.unlimited_force > sign * inputs[name]
            assert limited.any()
            np.testing.assert_array_equal(result.qfrc_actuator[limited], inputs[name][limited])


@pytest.mark.parametrize("backend", [pytest.param("nki", marks=pytest.mark.simulator),
                                     pytest.param("trn2", marks=pytest.mark.compiled)])
def test_rebind_basis_and_limits(run):
    from neuron_sim.actuation.pd.pd_modal_gain import kernel as modal

    inputs = _inputs(np.float32, 7)
    inputs["enabled"][:] = True
    kernel = modal.build(nv=4, ntask=3, nmode=2)
    before = run(kernel, inputs)
    inputs["basis"][-1] = [[0, 1], [1, 0], [0.5, -0.25]]
    inputs["force_min"][-1] = -0.01
    inputs["force_max"][-1] = 0.01
    after = run(kernel, inputs, "changed")
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old[:-1], new[:-1])
    assert not np.array_equal(before.kp[-1], after.kp[-1])
    assert np.any(np.abs(after.qfrc_actuator[-1]) == np.float32(0.01))


@pytest.mark.parametrize("backend", [pytest.param("nki", marks=pytest.mark.simulator),
                                     pytest.param("trn2", marks=pytest.mark.compiled)])
def test_lost_and_disabled(run):
    from neuron_sim.actuation.pd.pd_modal_gain import kernel as modal

    inputs = _inputs(np.float32, 7)
    inputs["enabled"][:] = True
    inputs["basis"] = [[1, 0], [1, 0], [0, 1]]
    inputs["jac"][0] = [[1, -1, 0], [0, 0, 1], [0, 0, 0], [0, 0, 0]]
    inputs["mass_response"][1] = 0
    inputs["frequency_hz"][2, 0] = 0
    inputs["enabled"][2, 1] = False
    inputs["force_min"] = 0.125
    result = run(modal.build(nv=4, ntask=3, nmode=2), inputs)
    np.testing.assert_array_equal(result.valid[:3], [[False, True], [False, False], [False, False]])
    np.testing.assert_array_equal(result.qfrc_actuator[0, [0, 2, 3]], 0.)
    np.testing.assert_array_equal(result.qvel[1:3], inputs["qvel"][1:3])
    assert (result.effective_inertia[2] > 0).all()


@pytest.mark.parametrize("backend", [pytest.param("nki", marks=pytest.mark.simulator),
                                     pytest.param("trn2", marks=pytest.mark.compiled)])
def test_dynamic_inertia(run):
    from neuron_sim.actuation.pd.pd_modal_gain import kernel as modal

    inputs = dict(xpos=0., jac=np.ones((3, 1, 1), np.float32), qvel=np.zeros((3, 1), np.float32),
                  mass_response=np.array([0.25, 1., 2.], np.float32)[:, None, None], target_xpos=1.,
                  target_vel=0., basis=[[1.]], frequency_hz=0.5, damping_ratio=0.75, timestep=0.125)
    result = run(modal.build(nv=1, ntask=1, nmode=1), inputs)
    np.testing.assert_array_equal(result.effective_inertia[:, 0], [4., 1., 0.5])
    assert np.all(np.diff(result.kp[:, 0, 0]) < 0)
    assert np.all(np.diff(result.kd[:, 0, 0]) < 0)
