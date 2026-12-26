"""Matrix trajectory, time derivative and simultaneous end-state PD references.

Exercise the same dynamic rotation segments in both NKI execution modes.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_rotation_curve import reference as pd_rotation_curve
from neuron_sim.actuation.pd.pd_rotation_curve import reference as numpy_ref
from tests.support import fixtures as testing


def _inputs(dtype, count=1):
    def batch(value):
        return np.repeat(np.asarray(value, dtype=dtype)[None], count, axis=0)

    return dict(
        inertia=batch([[3, 0.5, -0.5], [0.5, 2, 0.25], [-0.5, 0.25, 4]]),
        time=batch(2.75), start_time=batch(2), end_time=batch(4), timestep=batch(0.125),
        start_qpos=batch([0.5, -0.5, 0.5, 0.5]), end_qpos=batch([0, 0, 1, 0]),
        start_qvel=batch([0.5, -0.125, 0.75]), end_qvel=batch([-0.75, 0.25, 0.375]),
        qpos=batch([0.5, 0.5, 0.5, -0.5]), qvel=batch([0.25, 0.375, -0.5]),
        kp=batch([1.5, 2, 1]), kd=batch([0.5, 1, 0.75]), qfrc_applied=batch([-1, 0.5, 1]),
        force_min=batch([-np.inf] * 3), force_max=batch([np.inf] * 3), enabled=np.ones((count, 3), bool),
    )


def _matrix(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat / np.linalg.norm(quat))
    return matrix.reshape(3, 3)


def _log(matrix):
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, matrix.ravel())
    axis = quat[1:]
    length = np.linalg.norm(axis)
    if not length:
        return np.zeros(3)
    sign = np.sign(quat[0] or axis[np.argmax(np.abs(axis))])
    return sign * axis / length * (2 * np.arctan2(length, abs(quat[0])))


def _rodrigues(vector):
    angle = np.linalg.norm(vector)
    if not angle:
        return np.eye(3)
    cross = np.cross(np.eye(3), vector / angle)
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)


def _trajectory(row):
    start, end = _matrix(row['start_qpos']), _matrix(row['end_qpos'])
    duration = row['end_time'] - row['start_time']
    elapsed = row['time'] - row['start_time']
    if elapsed < 0 or elapsed > duration:
        return (start if elapsed < 0 else end), np.zeros(3)
    delta = _log(start.T @ end)

    def rotation(seconds):
        phase = seconds / duration
        left = _rodrigues(duration * (phase**3 - 2 * phase**2 + phase) * row['start_qvel'])
        center = _rodrigues((3 * phase**2 - 2 * phase**3) * delta)
        right = _rodrigues(duration * (phase**3 - phase**2) * row['end_qvel'])
        return start @ left @ center @ right

    target = rotation(elapsed)
    spacing = duration / 8192
    if elapsed < 2 * spacing or duration - elapsed < 2 * spacing:
        if elapsed > duration / 2:
            spacing = -spacing
        weights = [-25, 48, -36, 16, -3]
        offsets = range(5)
    else:
        weights = [1, -8, 8, -1]
        offsets = [-2, -1, 1, 2]
    derivative = sum(weight * rotation(elapsed + offset * spacing)
                     for weight, offset in zip(weights, offsets, strict=True)) / (12 * spacing)
    skew = target.T @ derivative
    return target, ((skew - skew.T) / 2)[[2, 0, 1], [1, 2, 0]]


def _reference(row):
    target, spin = _trajectory(row)
    relative = _matrix(row['qpos']).T @ target
    error = _log(relative)
    step = row['timestep']
    inertia = row['inertia']
    spring, damping = row['kp'] * row['enabled'], row['kd'] * row['enabled']
    system = np.block([[inertia, -step * np.eye(3)], [np.diag(damping + step * spring), np.eye(3)]])
    rhs = np.concatenate([inertia @ row['qvel'] + step * row['qfrc_applied'],
                          spring * error + damping * (relative @ spin)])
    raw = np.linalg.solve(system, rhs)[3:]
    torque = np.where(row['enabled'], np.maximum(row['force_min'], np.minimum(raw, row['force_max'])), 0)
    return target, spin, error, raw, torque, np.linalg.solve(inertia, torque + row['qfrc_applied'])


def _compare(actual, reference, dtype, field='qpos'):
    assert actual.shape == reference.shape and actual.dtype == dtype
    if dtype == np.float64:
        segment = {'actuator_force': 'actuation', 'qacc_smooth': 'solve_m'}.get(field, 'integrate_euler')
        testing.assert_fields({field: actual}, {field: reference}, segment)
    else:
        ratio = np.max(np.abs(actual - reference) / (16 * np.finfo(np.float32).eps * (1 + np.abs(reference))))
        assert ratio <= 1, (field, ratio)


def _check(inputs):
    dtype = inputs['inertia'].dtype
    rows = [_reference({name: value[index].astype(np.float64) for name, value in inputs.items()})
            for index in range(len(inputs['time']))]
    matrices, *expected = map(np.stack, zip(*rows, strict=True))
    result = pd_rotation_curve.step(**inputs)
    assert result.target_qpos.dtype == dtype and result.target_qpos.shape == (len(rows), 4)
    _compare(np.linalg.norm(result.target_qpos, axis=1), np.ones(len(rows)), dtype)
    actual = np.stack([_matrix(quat.astype(np.float64)) for quat in result.target_qpos])
    _compare(actual.astype(dtype), matrices, dtype)
    fields = ['qvel', 'qpos', 'actuator_force', 'actuator_force', 'qacc_smooth']
    for value, reference, field in zip(result[1:-1], expected, fields, strict=True):
        _compare(value, reference, dtype, field)
    np.testing.assert_array_equal(result.valid, inputs['enabled'], strict=True)
    np.testing.assert_array_equal(result.actuator_force[~result.valid], 0)
    return result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize('time', [1.75, 2, 2.25, 3, 3.875, 4, 4.5])
def test_noncoaxial_times(dtype, time):
    inputs = _inputs(dtype)
    inputs['time'][:] = time
    result = _check(inputs)
    if time <= 2 or time >= 4:
        key = 'start' if time <= 2 else 'end'
        np.testing.assert_array_equal(result.target_qpos, inputs[key + '_qpos'])
        np.testing.assert_array_equal(result.target_qvel, inputs[key + '_qvel'] if time in (2, 4) else 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_damping_in_current_axes(dtype):
    inputs = _inputs(dtype)
    inputs['kp'][:] = 0
    inputs['qvel'][:] = 0
    inputs['qfrc_applied'][:] = 0
    inputs['time'][:] = 2
    inputs['qpos'][:] = [1, 0, 0, 0]
    inputs['start_qpos'][:] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
    inputs['start_qvel'][:] = [0.5, 1, 0]
    result = _check(inputs)
    assert result.unlimited_force[0, 0] < 0 < result.target_qvel[0, 0]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_constant_rate_crosses_scalar_zero(dtype):
    inputs = _inputs(dtype, 7)
    inputs['time'][:] = np.linspace(2, 4, 7)
    inputs['start_qpos'][:] = [0.5, 0, 0, np.sqrt(0.75)]
    inputs['end_qpos'][:] = [0.5, 0, 0, -np.sqrt(0.75)]
    inputs['start_qvel'][:] = inputs['end_qvel'][:] = [0, 0, np.pi / 3]
    result = _check(inputs)
    half = inputs['time'].astype(np.float64) * np.pi / 6
    zeros = np.zeros_like(half)
    _compare(result.target_qpos, np.stack([np.cos(half), zeros, zeros, np.sin(half)], axis=1), dtype)
    _compare(result.target_qvel, np.stack([zeros, zeros, zeros + np.pi / 3], axis=1), dtype, 'qvel')


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize('scalar', [0, 1e-6, -1e-6])
def test_half_turn_and_signs(dtype, scalar):
    inputs = _inputs(dtype, 8)
    inputs['start_qpos'][:] = [1, 0, 0, 0]
    inputs['end_qpos'][:] = np.array([scalar, -1, 1, 0]) / np.sqrt(2 + scalar**2)
    for bit, key in enumerate(('start_qpos', 'end_qpos', 'qpos')):
        inputs[key][np.arange(8) & (1 << bit) != 0] *= -1
    result = _check(inputs)
    for value in result:
        np.testing.assert_array_equal(value, np.broadcast_to(value[0], value.shape))
    assert (result.target_qpos[0, 1] > 0) == (scalar <= 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_half_turn_endpoint_broadcast(dtype):
    inputs = _inputs(dtype, 3)
    inputs.update(start_qpos=[1, 0, 0, 0], end_qpos=[0, 0, 0, -1], qpos=[1, 0, 0, 0],
                  start_time=-1, end_time=1, time=[0, 1, 2], start_qvel=0, end_qvel=[0.25, -1, 0.5])
    result = pd_rotation_curve.step(**inputs)
    np.testing.assert_array_equal(result.target_qpos[1:], [[0, 0, 0, 1]] * 2)
    np.testing.assert_array_equal(result.target_qvel[1:], [[0.25, -1, 0.5], [0, 0, 0]])
    _compare(result.rotation_error[1:], np.array([[0, 0, np.pi]] * 2), dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize('small', [0, 1e-7])
def test_near_identity(dtype, small):
    inputs = _inputs(dtype)
    inputs['start_qpos'][:] = [1, 0, 0, 0]
    inputs['end_qpos'][:] = [-np.sqrt(1 - small**2), 0, -small, 0]
    _check(inputs)
    inputs['start_qvel'][:] = inputs['end_qvel'][:] = 0
    result = _check(inputs)
    assert (result.target_qvel[0, 1] > 0) == bool(small)
    if not small:
        np.testing.assert_array_equal(result.target_qvel, 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_clipped_coupled_feedback(dtype):
    inputs = _inputs(dtype, 3)
    inputs['force_min'][:] = [-0.125, 0.25, -0.25]
    inputs['force_max'][:] = [0.125, 0.25, 0.25]
    inputs['enabled'][1, 1] = False
    inputs['enabled'][2] = False
    inputs['qvel'][:, [0, 2]] = [10, -10]
    result = _check(inputs)
    np.testing.assert_array_equal(result.actuator_force[0], [-0.125, 0.25, 0.25])
    np.testing.assert_array_equal(result.unlimited_force[~result.valid], 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_uniform_random_batch(dtype):
    count = 129
    rng = np.random.default_rng(92019)
    inputs = _inputs(dtype, count)
    for key in ('start_qpos', 'end_qpos', 'qpos'):
        samples = rng.normal(size=(count, 4))
        inputs[key][:] = samples / np.linalg.norm(samples, axis=1, keepdims=True)
    for key in ('start_qvel', 'end_qvel', 'qvel'):
        inputs[key][:] = rng.uniform(-1, 1, (count, 3))
    inputs['start_time'][:] = rng.uniform(-2, 2, count)
    duration = rng.uniform(1, 4, count)
    inputs['end_time'][:] = inputs['start_time'] + duration
    inputs['time'][:] = inputs['start_time'] + duration * rng.random(count)
    inputs['timestep'][:] = rng.uniform(0.01, 0.15, count)
    inputs['force_min'][:] = -1
    inputs['force_max'][:] = 1
    inputs['enabled'][:] = rng.random((count, 3)) > 0.15
    _check(inputs)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize('end_time', [1, 2, np.inf])
def test_bad_duration(dtype, end_time):
    inputs = _inputs(dtype)
    with pytest.raises(ValueError, match='duration'):
        pd_rotation_curve.step(**{**inputs, 'end_time': end_time})


def _random(inputs, seed):
    rng = np.random.default_rng(seed)
    count = len(inputs["time"])
    for name in ("start_qpos", "end_qpos", "qpos"):
        poses = rng.normal(size=(count, 4))
        inputs[name][:] = poses / np.linalg.norm(poses, axis=1, keepdims=True)
    for name in ("start_qvel", "end_qvel", "qvel"):
        inputs[name][:] = rng.uniform(-1, 1, (count, 3))
    inputs["start_time"][:] = rng.uniform(-2, 2, count)
    duration = rng.uniform(1, 4, count)
    inputs["end_time"][:] = inputs["start_time"] + duration
    inputs["time"][:] = inputs["start_time"] + duration * rng.random(count)
    inputs["timestep"][:] = rng.uniform(0.01, 0.15, count)
    inputs["force_min"][:] = -1
    inputs["force_max"][:] = 1
    inputs["enabled"][:] = rng.random((count, 3)) > 0.15


def _case(case, count):
    inputs = _inputs(np.float32, count)
    if case == "random":
        _random(inputs, 92019)
    elif case == "endpoints":
        inputs["time"][:] = [1.75, 2, 2.25, 3, 3.875, 4, 4.5]
        inputs["end_qpos"] *= -1
    elif case == "half_turn":
        inputs["start_qpos"][:] = [1, 0, 0, 0]
        inputs["end_qpos"][:] = np.array([0, -1, 1, 0]) / np.sqrt(2)
        inputs["end_qpos"][:, 0] = np.repeat([0, 1e-6, -1e-6], 8)
        for bit, name in enumerate(("start_qpos", "end_qpos", "qpos")):
            inputs[name][np.arange(count) & (1 << bit) != 0] *= -1
    elif case == "tiny":
        inputs.update(start_qpos=[1, 0, 0, 0], end_qpos=[[-1, 0, 0, 0], [-1, 0, -1e-7, 0]],
                      start_qvel=0, end_qvel=0, qpos=[1, 0, 0, 0])
    elif case == "damping":
        inputs.update(time=2, qpos=[1, 0, 0, 0], start_qpos=[np.sqrt(.5), 0, 0, np.sqrt(.5)],
                      start_qvel=[.5, 1, 0], kp=0, qvel=0, qfrc_applied=0)
    elif case == "clipped":
        inputs.update(force_min=[-.125, .25, -.25], force_max=[.125, .25, .25])
        inputs["enabled"][1, 1] = False
        inputs["enabled"][2] = False
        inputs["qvel"][:, [0, 2]] = [10, -10]
    elif case == "half_endpoint":
        inputs.update(start_qpos=[1, 0, 0, 0], end_qpos=[0, 0, 0, -1], qpos=[1, 0, 0, 0],
                      start_time=-1, end_time=1, time=[0, 1, 2], start_qvel=0, end_qvel=[.25, -1, .5])
    elif case == "invalid_current":
        inputs["qpos"][0] = 0
        inputs["qpos"][1, 0] = np.nan
        inputs["qpos"][2, 2] = np.inf
        inputs["inertia"][3] = [[2, -.25, .125], [-.25, 1, 0], [.125, 0, 3]]
    return inputs


def _compiled(program, data, tmp_path):
    from neuron_sim.actuation.pd.pd_rotation_curve import kernel
    from tests.support import compiled

    batches = []
    for index, args in enumerate(program.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = compiled.compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert outputs[-1].dtype == np.int32 and np.isin(outputs[-1], [0, 1]).all()
        batches.append(outputs)
    values = [np.concatenate(parts)[:data.nenv, 0, 0, :] for parts in zip(*batches, strict=True)]
    values[-1] = values[-1].astype(bool)
    return kernel.RotationResult(*values)


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
@pytest.mark.parametrize(("case", "count"), [("noncoaxial", 1), ("endpoints", 7), ("half_turn", 24),
                                           ("tiny", 2), ("damping", 1), ("clipped", 3), ("half_endpoint", 3),
                                           ("invalid_current", 4), ("random", 129)])
def test_curve(level, case, count, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_rotation_curve import kernel

    inputs = _case(case, count)
    expected = numpy_ref.step(**inputs)
    data = kernel.bind(**inputs)
    if level == "nki":
        with _testing.simulator_only():
            actual = kernel.step(**inputs)
    else:
        actual = _compiled(kernel.build(), data, tmp_path)
    np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
    for name in expected._fields[:-1]:
        value, reference = getattr(actual, name), getattr(expected, name)
        assert value.shape == reference.shape and value.dtype == reference.dtype == np.float32
        error = np.abs(value.astype(np.float64) - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(reference.astype(np.float64))))
        assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape))
    endpoint = (data.time <= data.start_time) | (data.time >= data.end_time)
    for value, reference in zip(actual[:2], expected[:2], strict=True):
        np.testing.assert_array_equal(value[endpoint].view(np.uint32), reference[endpoint].view(np.uint32))
    for force in (actual.unlimited_force, actual.actuator_force):
        np.testing.assert_array_equal(force[~actual.valid], 0)
    if case == "half_turn":
        for value in actual:
            groups = value.reshape(3, 8, -1)
            np.testing.assert_array_equal(groups, np.broadcast_to(groups[:, :1], groups.shape))
    elif case == "tiny":
        np.testing.assert_array_equal(actual.target_qvel[0], 0)
        assert actual.target_qvel[1, 1] > 0
    elif case == "clipped":
        np.testing.assert_array_equal(actual.actuator_force[0], [-.125, .25, .25])
    elif case == "damping":
        assert actual.unlimited_force[0, 0] < 0 < actual.target_qvel[0, 0]
