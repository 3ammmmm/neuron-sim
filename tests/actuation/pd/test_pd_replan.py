"""Endpoint constraints and an independent implicit end-state solve.

Run identical command streams with separate reference and device histories.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_replan import reference as pd_replan
from neuron_sim.actuation.pd.pd_replan import reference as numpy_ref

CASES = [
    ('reverse', 1, 3), ('retarget', 7, 4), ('velocity', 3, 2), ('acceleration', 7, 2),
    ('duration', 5, 3), ('hold', 1, 4), ('instant', 7, 2), ('limits', 1, 2),
    ('disabled', 7, 3), ('local', 129, 3), ('asynchronous', 11, 3),
]


def _inputs(dtype, count=1):
    index = np.arange(count)[:, None]
    scale = 1 + index / 256
    return dict(inertia=(scale[:, :, None] * [[3, -0.5], [-0.5, 2]]).astype(dtype),
                qpos=scale * [0.75, -0.5], qvel=scale * [-0.5, 0.25],
                history=([0.25, -0.25], [0.5, -0.25], [-0.25, 0.5]),
                goal_qpos=scale * [1, -1], goal_qvel=[-0.25, 0.5], goal_qacc=[0.5, -0.75],
                duration=2, timestep=0.25, kp=[3, 4], kd=[2, 1], enabled=True,
                force_min=-20, force_max=20, qfrc_bias=[0.5, -0.25], qfrc_applied=[-0.125, 0.75])


def _basis(time):
    return np.array([[1, time, time**2, time**3, time**4, time**5],
                     [0, 1, 2*time, 3*time**2, 4*time**3, 5*time**4],
                     [0, 0, 2, 6*time, 12*time**2, 20*time**3]], dtype=float)


_CONSTRAINTS = np.vstack((_basis(-1), _basis(1)))
_INVERSE = np.rint(16 * np.linalg.inv(_CONSTRAINTS)) / 16
np.testing.assert_array_equal(_CONSTRAINTS @ _INVERSE, np.eye(6))


def _polynomial(start, goal, duration, elapsed):
    if elapsed >= duration:
        return goal
    half = duration / 2
    units = np.array([1, half, half**2])
    coefficients = _INVERSE @ np.concatenate((start * units, goal * units))
    return (_basis(elapsed / half - 1) @ coefficients) / units


def _compare(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert ratio.max() <= 1, ratio.max(axis=(1, 2))


def _reference_check(inputs, start=None, elapsed=None):
    dtype = inputs['inertia'].dtype
    shape = inputs['inertia'].shape[:2]

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape).astype(float)

    def batch(state):
        return np.stack([field(value) for value in state])

    initial = batch(inputs['history'] if start is None else start)
    goal = batch([inputs[key] for key in ('goal_qpos', 'goal_qvel', 'goal_qacc')])
    duration = field(inputs['duration'])
    steps = np.broadcast_to(np.asarray(inputs['timestep'], dtype=dtype).reshape(-1, 1), shape).astype(float)
    clock = steps if elapsed is None else field(elapsed)
    targets = np.empty_like(goal)
    for row, axis in np.ndindex(shape):
        targets[:, row, axis] = _polynomial(initial[:, row, axis], goal[:, row, axis],
                                             duration[row, axis], clock[row, axis])
    forces = np.empty((4, *shape))
    for row, matrix in enumerate(inputs['inertia'].astype(float)):
        def vector(name, index=row):
            return field(inputs[name])[index]

        dt = steps[row, 0]
        active = vector('enabled').astype(bool)
        stiffness = np.diag(active * vector('kp'))
        damping = np.diag(active * vector('kd'))
        position, velocity, acceleration = targets[:, row]
        bias = vector('qfrc_bias')
        external = vector('qfrc_applied') - bias
        feedforward = active * (matrix @ acceleration + bias)
        identity = np.eye(shape[1])
        zero = np.zeros_like(matrix)
        system = np.block([[identity, -dt * identity, zero],
                           [zero, matrix, -dt * identity],
                           [stiffness, damping, identity]])
        rhs = np.concatenate((vector('qpos'), matrix @ vector('qvel') + dt * external,
                              stiffness @ position + damping @ velocity + feedforward))
        raw = np.linalg.solve(system, rhs)[-shape[1]:]
        submitted = active * np.clip(raw, vector('force_min'), vector('force_max'))
        forces[:, row] = feedforward, raw, submitted, np.linalg.solve(matrix, submitted + external)

    with np.errstate(all='raise'):
        result = pd_replan.step(**inputs)
    _compare(np.stack(result[:-1]), np.concatenate((targets, forces)), dtype)
    inactive = field(inputs['enabled']) == 0
    np.testing.assert_array_equal(np.stack(result[3:6])[:, inactive], 0)
    clipped = (forces[1] < field(inputs['force_min'])) | (forces[1] > field(inputs['force_max']))
    np.testing.assert_array_equal(result.actuator_force[clipped], forces[2, clipped])
    history = result.history
    np.testing.assert_array_equal(history.start, initial)
    np.testing.assert_array_equal(history.goal, goal)
    np.testing.assert_array_equal(history.duration, duration)
    np.testing.assert_array_equal(history.elapsed, np.minimum(clock, duration))
    np.testing.assert_array_equal(history.current, result[:3])
    done = clock >= duration
    np.testing.assert_array_equal(np.stack(result[:3])[:, done], goal[:, done])
    for current, target in zip(history.current, result[:3], strict=True):
        assert not np.shares_memory(current, target)
    return result, targets


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('duration', [0, 0.125, 0.25, 0.5, 1, 2])
def test_endpoint_derivatives(dtype, duration):
    inputs = _inputs(dtype)
    inputs['duration'] = duration
    result, _ = _reference_check(inputs)
    if duration <= inputs['timestep']:
        start = inputs['history']
        inputs['history'] = result.history
        _reference_check(inputs, start, 0.5)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reverse_midflight(dtype):
    inputs = _inputs(dtype)
    start = inputs['history']
    for tick in range(1, 4):
        result, reference = _reference_check(inputs, start, tick / 4)
        inputs['history'] = result.history
    assert reference[1, 0, 0] > 0 and reference[2, 0, 0] != 0
    inputs.update(goal_qpos=[-1, 1], goal_qvel=0, goal_qacc=0, timestep=1 / 64)
    switched, _ = _reference_check(inputs, reference)
    assert switched.target_qvel[0, 0] > 0
    inputs.update(history=switched.history, timestep=63 / 64)
    reversed_step, _ = _reference_check(inputs, reference, 1)
    assert reversed_step.target_qvel[0, 0] < 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('key', ['goal_qvel', 'goal_qacc', 'duration'])
def test_one_axis_restarts(dtype, key):
    inputs = _inputs(dtype)
    initial = inputs['history']
    first, reference = _reference_check(inputs)
    inputs.update(history=first.history, duration=[2, 2])
    inputs[key][0] = 1
    reference[:, 0, 1] = np.asarray(initial)[:, 1]
    _reference_check(inputs, reference, [0.25, 0.5])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('speed', [-0.5, 0])
def test_repeated_target_with_clipping(dtype, speed):
    inputs = _inputs(dtype)
    inputs['qvel'][0, 0] = speed
    inputs.update(force_min=[-0.25, -20], force_max=[0.25, 20])
    start = inputs['history']
    limits = set()
    for tick in range(1, 10):
        result, _ = _reference_check(inputs, start, tick / 4)
        inputs['history'] = result.history
        limits.add(result.actuator_force[0, 0])
        inputs['qvel'] += 0.25 * result.qacc
        inputs['qpos'] += 0.25 * inputs['qvel']
    assert 0.25 in limits
    if speed == 0:
        assert -0.25 in limits


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [7, 129])
def test_asynchronous(dtype, count):
    inputs = _inputs(dtype, count)
    index = np.arange(count)
    inputs.update(duration=np.array([0, 0.25, 0.5, 1, 2])[(index[:, None] + [0, 2]) % 5],
                  timestep=(1 + index % 4) / 8, enabled=(index[:, None] + [0, 1]) % 3 != 0,
                  force_min=[0.25, -2], force_max=[2, 0.5])
    initial = inputs['history']
    for tick in range(1, 4):
        result, _ = _reference_check(inputs, initial, tick * inputs['timestep'][:, None])
        np.testing.assert_array_equal(result.actuator_force[~inputs['enabled']], 0)
        inputs['history'] = result.history


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_pure_feedforward(dtype):
    inputs = _inputs(dtype)
    inputs.update(kp=0, kd=0, qfrc_applied=0)
    result, reference = _reference_check(inputs)
    _compare(result.qacc[None], reference[2:], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_replan_and_history_isolation(dtype):
    inputs = _inputs(dtype, 129)
    initial = np.asarray(inputs['history'])[:, None, :]
    first, reference = _reference_check(inputs)
    old_goal = inputs['goal_qpos'].copy()
    inputs['goal_qpos'][::2, 1] *= -1
    first.target_qacc.fill(0)
    np.testing.assert_array_equal(first.history.goal[0], old_goal)
    np.testing.assert_array_equal(first.history.current, reference)
    inputs.update(history=first.history, timestep=0.125)
    changed = inputs['goal_qpos'] != old_goal
    start = np.where(changed, reference, initial)
    _reference_check(inputs, start, np.where(changed, 0.125, 0.375))
    np.testing.assert_array_equal(first.history.elapsed, 0.25)
    np.testing.assert_array_equal(first.history.current, reference)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('key', 'value'), [('duration', -1), ('duration', np.nan), ('timestep', 0)])
def test_invalid_clock(dtype, key, value):
    inputs = _inputs(dtype)
    inputs[key] = value
    with pytest.raises(ValueError):
        pd_replan.step(**inputs)


def _frames(case, count, steps):
    scale = 1 + np.arange(count, dtype=np.float32)[:, None] / 256
    mass = np.array([[3, -.5], [-.5, 2]], np.float32)
    command = dict(inertia=scale[:, :, None] * mass, qpos=scale * [.75, -.5], qvel=scale * [-.5, .25],
                   goal_qpos=scale * [1, -1], goal_qvel=[-.25, .5], goal_qacc=[.5, -.75],
                   duration=2, timestep=.25, kp=[3, 4], kd=[2, 1], qfrc_bias=[.5, -.25], qfrc_applied=[-.125, .75])
    for frame in range(steps):
        if case == 'reverse' and frame == 2:
            command.update(goal_qpos=[-1, 1])
        elif case == 'retarget':
            command.update(goal_qpos=scale * [1 - frame * .5, -1 + frame * .25])
        elif case == 'velocity' and frame:
            command.update(goal_qvel=[-.25, -.125])
        elif case == 'acceleration' and frame:
            command.update(goal_qacc=[-.5, -.75])
        elif case == 'duration' and frame:
            command.update(duration=[1., 2.])
        elif case == 'hold':
            command.update(duration=[.5, .625])
        elif case == 'instant':
            command.update(duration=[0., 2.], goal_qacc=[frame - .25, -.75])
        elif case == 'limits':
            command.update(force_min=[-2, -.5], force_max=[.75, 2])
        elif case == 'disabled':
            command.update(enabled=[frame == 2, True], force_min=[1., -20.])
        elif case == 'local' and frame == 1:
            command['goal_qpos'][[0, 127, 128], [1, 0, 1]] *= -1
        elif case == 'asynchronous':
            command.update(timestep=np.linspace(.125, .375, count, dtype=np.float32), duration=[.75, 1.5])
        yield command


def _compiled(kernel, data, folder):
    from tests.support import compiled

    parts = {name: [] for name in kernel.writes}
    for batch, args in enumerate(kernel.batches(data)):
        target = folder / str(batch)
        target.mkdir(parents=True)
        neff, result = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(target), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        counts = compiled.instruction_counts(target)
        assert counts['TENSOR_TENSOR'] and counts['RECIPROCAL'] and counts['COPY_PREDICATED']
        for name, tile in zip(parts, result, strict=True):
            host = getattr(data, name)
            assert tile.dtype == host.dtype and tile.shape[:2] == (128, kernel.G)
            parts[name].append(tile.reshape(128 * kernel.G, *host.shape[1:]))
    return data.replace(**{name: np.concatenate(chunks)[:data.nenv] for name, chunks in parts.items()})


def _bits(actual, expected):
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32), strict=True)


def _kernel_check(actual, expected, command):
    state, reference = actual.history, expected.history
    for got, want in zip((*state.goal, state.duration, state.elapsed),
                         (*reference.goal, reference.duration, reference.elapsed), strict=True):
        _bits(got, want)
    done = reference.elapsed == reference.duration
    for got, goal, current in zip(actual[:3], reference.goal, state.current, strict=True):
        _bits(got[done], goal[done])
        _bits(got, current)
        assert not np.shares_memory(got, current)
    disabled = ~np.broadcast_to(command.get('enabled', True), done.shape)
    for index in (3, 4, 5):
        _bits(actual[index][disabled], expected[index][disabled])
    clipped = expected.unlimited_force != expected.actuator_force
    _bits(actual.actuator_force[clipped], expected.actuator_force[clipped])
    got = np.stack((*actual[:-1], *state.start, *state.current))
    want = np.stack((*expected[:-1], *reference.start, *reference.current))
    assert got.shape == want.shape and got.dtype == want.dtype == np.float32
    error = np.abs(got.astype(float) - want)
    ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(want.astype(float))))
    assert ratio.max() <= 1, ratio.max(axis=(1, 2))


def _run(case, count, steps, folder=None):
    import nki

    from neuron_sim.actuation.pd.pd_replan import kernel as device

    kernel = device.build(nv=2)
    device_history = reference_history = ([.25, -.25], [.5, -.25], [-.25, .5])
    for frame, command in enumerate(_frames(case, count, steps)):
        expected = numpy_ref.step(history=reference_history, **command)
        with patch.object(numpy_ref, 'step', side_effect=AssertionError('unexpected reference call')):
            data = device.bind(history=device_history, **command)
            if folder is None:
                with patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
                    result = kernel.simulate(data)
                assert simulate.call_count == (count + 127) // 128
                assert all(call.args == (kernel.function,) for call in simulate.call_args_list)
            else:
                result = _compiled(kernel, data, folder / str(frame))
            actual = device.unpack(result)
        _kernel_check(actual, expected, command)
        device_history, reference_history = actual.history, expected.history


@pytest.mark.simulator
@pytest.mark.parametrize('case,count,steps', CASES)
def test_nki(case, count, steps):
    _run(case, count, steps)


@pytest.mark.compiled
@pytest.mark.parametrize('case,count,steps', CASES)
def test_trn2(case, count, steps, tmp_path):
    _run(case, count, steps, tmp_path)
