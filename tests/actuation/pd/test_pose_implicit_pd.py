"""Independent generalized-velocity solve and MuJoCo rotation checks.

Run the same pose-drive cases through NKI and trn2 compiler simulation.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.actuation.pd.pose_implicit_pd import reference as pose_implicit_pd
from neuron_sim.actuation.pd.pose_implicit_pd import reference as numpy_ref


def _inputs(dtype, nenv=1, nv=4):
    rng = np.random.default_rng(48)

    def sample(*shape):
        return rng.uniform(-0.5, 0.5, (nenv, *shape)).astype(dtype)

    def quat():
        value = sample(4)
        return value / np.linalg.norm(value, axis=1, keepdims=True)

    basis = sample(nv, nv)
    return dict(xpos=sample(3), xquat=quat(), target_xpos=sample(3), target_xquat=quat(),
                jac=sample(nv, 6), mass_response=basis @ basis.swapaxes(1, 2) + np.eye(nv, dtype=dtype),
                qvel=sample(nv), target_vel=sample(6), kp=1 + sample(6), kd=1 + sample(6),
                timestep=0.12 + sample() / 5, enabled=sample(6) > -0.3,
                force_min=-0.5 + sample(nv), force_max=0.5 + sample(nv))


def _dense(xpos, xquat, target_xpos, target_xquat, jac, mass_response, qvel, target_vel,
           kp, kd, timestep, enabled, force_min, force_max):
    current = xquat / np.linalg.norm(xquat)
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, current)
    frame = matrix.reshape(3, 3)
    local = np.empty(3)
    mujoco.mju_subQuat(local, target_xquat / np.linalg.norm(target_xquat), current)
    error = np.concatenate((target_xpos - xpos, frame @ local))
    response = jac.T @ (mass_response @ jac)
    valid = enabled & ((kp + kd) > 0) & (np.diag(response) > 0)
    bias = valid * (kp * error + kd * target_vel)
    slope = np.diag(valid * (kd + timestep * kp))
    system = np.block([[np.eye(qvel.size), -timestep * mass_response @ jac],
                       [slope @ jac.T, np.eye(6)]])
    feedback = np.linalg.solve(system, np.concatenate((qvel, bias)))[-6:]
    raw = jac @ feedback
    submitted = np.minimum(force_max, np.maximum(force_min, raw))
    submitted[~np.any(jac[:, valid], axis=1)] = 0
    qacc = mass_response @ submitted
    delta = timestep * qacc
    end = qvel + delta
    velocity = jac.T @ end
    mujoco.mju_quatIntegrate(current, frame.T @ velocity[3:], timestep)
    return (error, response, feedback, raw, submitted, qacc, delta, end, velocity,
            xpos + timestep * velocity[:3], current, valid)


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
    before = {key: value.copy() for key, value in inputs.items()}
    rows = [_dense(**{key: value[index].astype(bool if key == "enabled" else float)
                      for key, value in before.items()}) for index in range(len(inputs["qvel"]))]
    expected = tuple(map(np.stack, zip(*rows, strict=True)))
    result = pose_implicit_pd.step(**inputs)
    fields = ("qpos", "qacc_smooth", "actuator_force", "qfrc_actuator", "qfrc_actuator", "qacc_smooth",
              "qvel", "qvel", "qvel", "qpos", "qpos")
    for actual, reference, field in zip(result[:-1], expected[:-1], fields, strict=True):
        assert actual.dtype == inputs["mass_response"].dtype
        _compare(actual, reference, field)
    np.testing.assert_array_equal(result.valid, expected[-1], strict=True)
    np.testing.assert_array_equal(result.feedback[~result.valid], 0)
    for key, value in inputs.items():
        np.testing.assert_array_equal(value, before[key])
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv,nv", [(1, 2), (7, 8), (129, 5)])
def test_dense_batch(dtype, nenv, nv):
    _reference_check(_inputs(dtype, nenv, nv))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_shared_dof_couples_translation_to_rotation(dtype):
    result = pose_implicit_pd.step(0, [1, 0, 0, 0], [[[1, 0, 0, 0, 0, 1]]], [[0]],
                                   np.ones((1, 1, 1), dtype), [3, 0, 0], [1, 0, 0, 0], 0, 1, 0, 1)
    _compare(result.feedback, np.array([[2., 0, 0, 0, 0, -1]]), "actuator_force")
    _compare(result.qvel, np.ones((1, 1)), "qvel")
    _compare(result.xquat, np.array([[np.cos(0.5), 0, 0, np.sin(0.5)]]), "qpos")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("sign", [-1, 1])
def test_saturation_changes_unclipped_velocity(dtype, sign):
    result = pose_implicit_pd.step(0, [1, 0, 0, 0], [[[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0]]],
                                   [[0, 0]], np.array([[[2, 1], [1, 2]]], dtype), [sign * 8, 0, 0],
                                   [1, 0, 0, 0], 0, 1, 0, 1, [-1, -2], [1, 2])
    _compare(result.unlimited_force, sign * np.array([[3., -1]]), "qfrc_actuator")
    _compare(result.qfrc_actuator, sign * np.array([[1., -1]]), "qfrc_actuator")
    _compare(result.qvel, sign * np.array([[1., -1]]), "qvel")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("key", ["xquat", "target_xquat"])
def test_quaternion_sign(dtype, key):
    inputs = _inputs(dtype, 7)
    first = _reference_check(inputs)
    inputs[key] *= -1
    second = _reference_check(inputs)
    np.testing.assert_array_equal(first.feedback, second.feedback)
    np.testing.assert_array_equal(first.qvel, second.qvel)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_half_turn(dtype):
    result = pose_implicit_pd.step(0, [1, 0, 0, 0], np.eye(6)[None], np.zeros((1, 6)),
                                   np.eye(6, dtype=dtype)[None], 0, [0, 0, -1, 0], 0, 1, 0, 1)
    _compare(result.feedback, np.array([[0., 0, 0, 0, np.pi / 2, 0]]), "actuator_force")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("gain", ["kp", "kd"])
def test_single_gain_partial_axes(dtype, gain):
    inputs = _inputs(dtype, 7)
    inputs[gain].fill(0)
    inputs["enabled"][:] = [True, False, True, False, True, True]
    inputs["kp"][:, 2] = inputs["kd"][:, 2] = 0
    _reference_check(inputs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("inactive", ["disabled", "immobile", "gainless"])
def test_no_drive_with_positive_lower_bound(dtype, inactive):
    inputs = _inputs(dtype, 7)
    inputs["force_min"].fill(1)
    inputs["force_max"].fill(2)
    if inactive == "disabled":
        inputs["enabled"].fill(False)
    elif inactive == "immobile":
        inputs["mass_response"].fill(0)
    else:
        inputs["kp"].fill(0)
        inputs["kd"].fill(0)
    result = _reference_check(inputs)
    np.testing.assert_array_equal(result.qfrc_actuator, 0)
    np.testing.assert_array_equal(result.qvel, inputs["qvel"])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_next_step_changes_gains_and_targets(dtype):
    inputs = _inputs(dtype, 7)
    first = _reference_check(inputs)
    inputs.update(xpos=first.xpos, xquat=first.xquat, qvel=first.qvel,
                  kp=inputs["kd"], kd=inputs["kp"], target_vel=-inputs["target_vel"])
    _reference_check(inputs)


CASES = ("shared", "upper", "lower", "half", "tie", "dense", "tail", "disabled", "immobile",
         "gainless", "spring", "damping", "partial", "opposite", "undriven", "switch")


def _case(case):
    if case in ("shared", "upper", "lower", "half", "tie"):
        args = dict(xpos=0, xquat=[1, 0, 0, 0], jac=np.eye(6, dtype=np.float32)[None],
                    qvel=np.zeros((1, 6)), mass_response=np.eye(6, dtype=np.float32)[None],
                    target_xpos=0, target_xquat=[1, 0, 0, 0], target_vel=0, kp=1, kd=0, timestep=1)
        if case == "shared":
            args.update(jac=[[[1, 0, 0, 0, 0, 1]]], mass_response=np.ones((1, 1, 1), np.float32),
                        qvel=[[0]], target_xpos=[3, 0, 0])
        elif case in ("upper", "lower"):
            args.update(jac=[[[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0]]], qvel=[[0, 0]],
                        mass_response=np.array([[[2, 1], [1, 2]]], np.float32), force_min=[-1, -2],
                        force_max=[1, 2], target_xpos=[8 if case == "upper" else -8, 0, 0])
        else:
            root = np.sqrt(0.5)
            args.update(target_xquat=[0, 0, -1, 0] if case == "half" else [0, -root, root, 0])
        return args
    args = _inputs(np.float32, 129 if case == "tail" else 7, 8 if case == "dense" else 5)
    if case in ("disabled", "immobile", "gainless"):
        args.update(force_min=1, force_max=2)
        if case == "disabled":
            args.update(enabled=False)
        elif case == "immobile":
            args["mass_response"].fill(0)
        else:
            args.update(kp=0, kd=0)
    elif case in ("spring", "damping"):
        args["kd" if case == "spring" else "kp"].fill(0)
    elif case == "partial":
        args["enabled"][:] = [True, False, True, False, True, True]
        args["kp"][:, 2] = args["kd"][:, 2] = 0
        args["jac"][:, :, 4] = 0
    elif case == "opposite":
        args.update(target_xquat=-args["xquat"])
    elif case == "undriven":
        args["jac"][:, -1] = 0
        args["force_min"][:, -1] = args["force_max"][:, -1] = 1
    return args


def _compiled(kernel, data, folder):
    from neuron_sim.actuation.pd.pose_implicit_pd import kernel as drive

    from tests.support import compiled

    batches = []
    for index, inputs in enumerate(kernel.batches(data)):
        path = folder / str(index)
        path.mkdir(parents=True)
        neff, output = compiled.compile_trn2(kernel.function, *inputs, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert len(output) == len(kernel.writes)
        assert output[-1].dtype == np.int32
        assert np.isin(output[-1], [0, 1]).all()
        batches.append(output)
    fields = []
    for name, tiles in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        shape = getattr(data, name).shape
        array = np.concatenate(tiles)[:data.nenv].reshape(shape)
        fields.append(array.astype(bool) if name == "valid" else array)
    return drive.PoseResult(*fields)


def _check(result, expected):
    from neuron_sim.actuation.pd.pose_implicit_pd import kernel as drive

    errors = {}
    for name, actual, reference in zip(drive.BINDING.writes, result, expected, strict=True):
        assert actual.shape == reference.shape
        if name == "valid":
            np.testing.assert_array_equal(actual, reference, strict=True)
            continue
        assert actual.dtype == np.float32
        bound = 16 * np.finfo(np.float32).eps * (np.abs(reference.astype(float)) + 1)
        diff = np.abs(actual.astype(float) - reference)
        ratio = (diff / bound).max()
        assert ratio <= 1, (name, ratio)
        errors[name] = (float(ratio), float(diff.max()))
    np.testing.assert_array_equal(result.feedback[~result.valid], 0)


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("compiler", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("case", CASES)
def test_pose(case, level, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pose_implicit_pd import kernel as drive

    args = _case(case)
    kernel = drive.build(nv=args["mass_response"].shape[1])

    def run(inputs, frame):
        data = drive.bind(**inputs)
        if level == "nki":
            with _testing.simulator_only():
                state = kernel.simulate(data)
            return drive.PoseResult(*(getattr(state, name) for name in kernel.writes))
        return _compiled(kernel, data, tmp_path / frame)

    actual = run(args, "first")
    reference = numpy_ref.step(**args)
    _check(actual, reference)
    if case == "shared":
        np.testing.assert_allclose(actual.feedback, [[2, 0, 0, 0, 0, -1]], rtol=0, atol=16 * np.finfo(np.float32).eps)
    elif case in ("upper", "lower"):
        sign = 1 if case == "upper" else -1
        np.testing.assert_array_equal(actual.qfrc_actuator[:, 0], sign)
        np.testing.assert_allclose(actual.qvel, [[sign, -sign]], rtol=0, atol=16 * np.finfo(np.float32).eps)
    elif case in ("disabled", "immobile", "gainless"):
        np.testing.assert_array_equal(actual.qfrc_actuator, 0)
        np.testing.assert_array_equal(actual.qvel, args["qvel"], strict=True)
    elif case == "undriven":
        np.testing.assert_array_equal(actual.qfrc_actuator[:, -1], 0)
    elif case in ("dense", "tail"):
        rows = [_dense(**{name: value[index].astype(bool if name == "enabled" else float)
                          for name, value in args.items()}) for index in range(len(args["qvel"]))]
        _check(actual, tuple(map(np.stack, zip(*rows, strict=True))))
    elif case == "switch":
        def advance(state):
            return dict(args, xpos=state.xpos, xquat=state.xquat, qvel=state.qvel, kp=args["kd"], kd=args["kp"],
                        target_vel=-args["target_vel"], target_xpos=-args["target_xpos"], target_xquat=args["xquat"])

        _check(run(advance(actual), "second"), numpy_ref.step(**advance(reference)))
