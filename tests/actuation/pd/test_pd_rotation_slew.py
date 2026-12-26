"""Independent SO(3) trajectories and end-velocity/torque block solves.

Compare raw dynamic launches and independently advanced histories.
"""

from itertools import count
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_rotation_slew import reference
from neuron_sim.actuation.pd.pd_rotation_slew import reference as pd_rotation_slew
from tests.support import compiled


def _matrix(quat):
    result = np.empty(9)
    quat = np.asarray(quat, dtype=np.float64)
    mujoco.mju_quat2Mat(result, quat / np.linalg.norm(quat))
    return result.reshape(3, 3)


def _log(matrix):
    skew = matrix - matrix.T
    vector = skew[[2, 0, 1], [1, 2, 0]] / 2
    sine = np.linalg.norm(vector)
    cosine = (matrix.trace() - 1) / 2
    if cosine < -0.5:
        symmetric = (matrix + matrix.T) / 2 - cosine * np.eye(3)
        column = symmetric[:, np.argmax(symmetric.diagonal())]
        axis = column / np.linalg.norm(column)
        if axis @ vector < 0:
            axis = -axis
    elif sine:
        axis = vector / sine
    else:
        return np.zeros(3)
    return axis * np.arctan2(sine, cosine)


def _advance(previous, velocity, command, timestep, velocity_max, acceleration_max):
    error = _log(_matrix(command) @ previous.T)
    angle = np.linalg.norm(error)
    budget = acceleration_max * timestep
    speed = angle / timestep
    if budget:
        steps = 1
        while speed > budget * steps:
            speed -= budget * steps
            steps += 1
        speed = budget * (steps - 1) + speed / steps
    desired = error * (min(velocity_max, speed) / angle) if angle else np.zeros(3)
    change = desired - velocity
    length = np.linalg.norm(change)
    updated = velocity + change * (budget / length) if length > budget else desired
    first, second, third = timestep * updated
    cross = np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])
    turn = timestep * np.linalg.norm(updated)
    rotation = np.eye(3) + np.sinc(turn / np.pi) * cross + 0.5 * np.sinc(turn / (2 * np.pi))**2 * cross @ cross
    return rotation @ previous, updated


def _reference(previous, velocity, submitted, inertia, qpos, qvel, command, timestep, velocity_max, acceleration_max,
               kp, kd, qfrc_applied, force_min, force_max, enabled, reset):
    """Only at a matrix half-turn, resolve the axis sign at the rounded PD interface."""
    current = _matrix(qpos)
    if reset:
        target, spin = current, np.zeros(3)
    else:
        target, spin = _advance(previous, velocity, command, timestep, velocity_max, acceleration_max)
    error = _log(current.T @ target)
    if abs(np.linalg.norm(error) - np.pi) < 16 * np.finfo(float).eps:
        measured = qpos.astype(submitted.dtype)
        scalar = measured[0] * submitted[0] + np.sum(measured[1:] * submitted[1:])
        pivot = np.argmax(np.abs(error))
        direction = _relative_axis_sign(measured, submitted, pivot) * np.sign(scalar) if scalar else 1
        if direction * error[pivot] < 0:
            error = -error
    system = np.block([[inertia, -timestep * np.eye(3)],
                       [np.diag(enabled * (kd + timestep * kp)), np.eye(3)]])
    rhs = np.concatenate([inertia @ qvel + timestep * qfrc_applied,
                          enabled * (kp * error + kd * (current.T @ spin))])
    raw = np.linalg.solve(system, rhs)[3:]
    torque = np.where(enabled, np.clip(raw, force_min, force_max), 0)
    return target, spin, error, raw, torque, np.linalg.solve(inertia, qfrc_applied + torque)


def _relative_axis_sign(measured, submitted, pivot):
    relative = np.empty(4)
    conjugate = measured.astype(float)
    conjugate[1:] *= -1
    mujoco.mju_mulQuat(relative, conjugate, submitted.astype(float))
    return np.sign(relative[1 + pivot])


def _reference_compare(actual, expected, dtype):
    assert actual.shape == expected.shape
    eps = np.finfo(np.float32).eps * 16 if dtype == np.float32 else np.finfo(np.float64).eps * 256
    ratio = np.max(np.abs(actual.astype(np.float64) - expected) / (eps * (1 + np.abs(expected))))
    assert ratio <= 1, ratio
    return ratio


def _reference_inputs(dtype, count=1):
    def batch(value):
        return np.repeat(np.asarray(value, dtype=dtype)[None], count, axis=0)

    return dict(inertia=batch([[2, 0.5, -0.25], [0.5, 3, 0.5], [-0.25, 0.5, 2]]),
                qpos=batch([0.5, -0.5, 0.5, 0.5]), qvel=batch([0.2, -0.4, 0.1]),
                command=batch([1, 3, -2, 4]), previous_qpos=batch([1, 0, 0, 0]), previous_qvel=batch([0, 0, 0]),
                kp=batch([2, 1, 1.5]), kd=batch([1, 0.75, 0.5]), qfrc_applied=batch([0.5, -1, 0.25]),
                timestep=batch(0.125), velocity_max=batch(1.5), acceleration_max=batch(4),
                force_min=batch([-1, -2, -0.5]), force_max=batch([1, 2, 0.5]),
                enabled=np.ones((count, 3), bool), reset=np.zeros(count, bool))


def _check(inputs, state=None):
    dtype = inputs['inertia'].dtype
    original = {key: value.copy() for key, value in inputs.items()}
    result = pd_rotation_slew.step(**inputs)
    for key, value in original.items():
        np.testing.assert_array_equal(inputs[key], value, strict=True)
    if state is None:
        state = np.stack([_matrix(quat) for quat in inputs['previous_qpos']]), inputs['previous_qvel'].astype(float)
    rows = []
    for index, (previous, velocity) in enumerate(zip(*state, strict=True)):
        row = {key: value[index].astype(float) for key, value in inputs.items() if not key.startswith('previous_')}
        rows.append(_reference(previous, velocity, result.target_qpos[index], **row))
    expected = [np.stack(values) for values in zip(*rows, strict=True)]
    assert all(value.dtype == dtype for value in result[:6])
    matrices = np.stack([_matrix(quat) for quat in result.target_qpos])
    for actual, ref in zip((matrices, *result[1:6]), expected, strict=True):
        _reference_compare(actual, ref, dtype)
    _reference_compare(np.linalg.norm(result.target_qpos, axis=1), np.ones(len(rows)), dtype)
    np.testing.assert_array_equal(result.valid, inputs['enabled'], strict=True)
    np.testing.assert_array_equal(result.actuator_force[~result.valid], 0)
    for bound in ('force_min', 'force_max'):
        clipped = result.valid & (expected[4] == inputs[bound])
        np.testing.assert_array_equal(result.actuator_force[clipped], inputs[bound][clipped])
    for history, value in zip(result.history, result[:2], strict=True):
        np.testing.assert_array_equal(history, value, strict=True)
        assert not np.shares_memory(history, value)
    active = ~inputs['reset']
    assert np.all(np.sum(result.target_qpos[active] * inputs['previous_qpos'][active], axis=1) >= 0)
    return result, expected[:2]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize('scalar', [1.0, 1e-4, 0.0, -1e-4, -1.0])
def test_short_arc_and_antipodes(dtype, scalar):
    inputs = _reference_inputs(dtype)
    inputs['command'][:] = [scalar, -2, 2, 1]
    inputs['acceleration_max'][:] = 20
    positive, _ = _check(inputs)
    inputs['command'] *= -1
    inputs['qpos'] *= -1
    negative, _ = _check(inputs)
    for first, second in zip(positive[:7], negative[:7], strict=True):
        np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize('angle', [0, 1e-8, 0.03125, 0.125])
def test_arrival_and_braking(dtype, angle):
    inputs = _reference_inputs(dtype)
    inputs['command'][:] = [-np.cos(angle / 2), 0, -np.sin(angle / 2), 0]
    result, state = _check(inputs)
    for _ in range(3):
        inputs['previous_qpos'], inputs['previous_qvel'] = result.history
        inputs['command'] *= -1
        result, state = _check(inputs, state)
    np.testing.assert_array_equal(result.target_qvel, 0)
    assert result.target_qpos[0, 0] > 0
    if angle:
        assert result.target_qpos[0, 2] > 0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_turns_and_partial_reset(dtype, count):
    inputs = _reference_inputs(dtype, count)
    rows = np.arange(count)
    inputs['timestep'] += (rows % 5) / 64
    inputs['velocity_max'] += (rows % 3) / 8
    inputs['acceleration_max'] += rows % 4
    inputs['previous_qpos'][:] = [2, 1, -1, 0]
    inputs['previous_qvel'][:] = [0.25, -0.5, 0.5]
    inputs['enabled'][1::3, 1] = False
    inputs['force_min'][2::4, 0] = inputs['force_max'][2::4, 0] = 0.25
    state = None
    for index in range(10):
        if index == 4:
            inputs['command'][:] = [2, -3, 2, -1]
        inputs['command'][::2] *= -1
        inputs['qpos'][1::2] = [1, 2, 0, -1]
        inputs['reset'][:] = (index == 6) & (rows % 4 == 0)
        reset = inputs['reset']
        inputs['previous_qpos'][reset] = np.nan
        inputs['previous_qvel'][reset] = np.nan
        result, state = _check(inputs, state)
        np.testing.assert_array_equal(result.target_qvel[reset], 0)
        np.testing.assert_array_equal(result.target_qpos[reset], inputs['qpos'][reset])
        inputs['previous_qpos'], inputs['previous_qvel'] = result.history


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_reversal_at_speed_limit(dtype):
    inputs = _reference_inputs(dtype)
    inputs['command'][:] = [1, -1, 0, 0]
    inputs['previous_qvel'][:] = [1.5, 0, 0]
    state = None
    for speed in (1, 0.5, 0, -0.5, -1, -1.5, -1.5):
        result, state = _check(inputs, state)
        np.testing.assert_array_equal(result.target_qvel, [[speed, 0, 0]])
        inputs['previous_qpos'], inputs['previous_qvel'] = result.history


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize('limit', ['velocity_max', 'acceleration_max'])
def test_zero_limit(dtype, limit):
    inputs = _reference_inputs(dtype)
    inputs[limit][:] = 0
    result, _ = _check(inputs)
    np.testing.assert_array_equal(result.target_qpos, inputs['previous_qpos'])
    np.testing.assert_array_equal(result.target_qvel, 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_reference_half_turn_arrival(dtype):
    inputs = _reference_inputs(dtype, 2)
    inputs['command'][:] = [[0, -2, 2, 1], [0, 2, -2, -1]]
    inputs['velocity_max'][:] = 32
    inputs['acceleration_max'][:] = 256
    result, _ = _check(inputs)
    np.testing.assert_array_equal(result.target_qpos[0], result.target_qpos[1])
    assert np.all(result.target_qpos[:, 1] > 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_reset_ignores_stale_input(dtype):
    inputs = _reference_inputs(dtype, 3)
    inputs['reset'][1] = True
    inputs['command'][1] = np.nan
    inputs['previous_qpos'][1] = 0
    inputs['previous_qvel'][1] = np.inf
    result = pd_rotation_slew.step(**inputs)
    np.testing.assert_array_equal(result.target_qpos[1], inputs['qpos'][1])
    np.testing.assert_array_equal(result.target_qvel[1], 0)
    np.testing.assert_array_equal(result.rotation_error[1], 0)
    np.testing.assert_array_equal(result.target_qpos[0], result.target_qpos[2])
    assert np.any(result.target_qvel[0])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize('field,value', [('timestep', 0), ('velocity_max', -1), ('acceleration_max', np.inf),
                                         ('previous_qvel', 2), ('previous_qpos', 0), ('command', np.nan)])
def test_invalid_reference(dtype, field, value):
    inputs = _reference_inputs(dtype)
    inputs[field][:] = value
    with pytest.raises(ValueError):
        pd_rotation_slew.step(**inputs)


_BOUND = 16 * float(np.finfo(np.float32).eps)


@pytest.fixture(params=[pytest.param('nki', marks=[pytest.mark.simulator, pytest.mark.compiled]),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    from neuron_sim.actuation.pd.pd_rotation_slew import kernel
    from tests.support.kernel_contract_checks import simulator_only

    program = kernel.build()
    assert program.sbuf_peak <= 212984
    compile_trn2 = compiled.namespace()['compile_trn2']
    batches = count()

    def run(inputs):
        data = kernel.bind(**inputs)
        if request.param == 'nki':
            with simulator_only():
                result = program.simulate(data)
            return {name: getattr(result, name) for name in program.writes}
        chunks = {name: [] for name in program.writes}
        for args in program.batches(data):
            folder = tmp_path / str(next(batches))
            folder.mkdir()
            neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            for name, value in zip(program.writes, outputs, strict=True):
                assert value.dtype == (np.int32 if name == 'valid' else np.float32)
                chunks[name].append(value.reshape(128, -1))
        return {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}

    return run


def _inputs(count):
    rng = np.random.default_rng(167)
    rows = np.arange(count)
    factors = rng.uniform(-.4, .4, (count, 3, 3))
    inertia = factors @ factors.transpose(0, 2, 1) + np.diag([1., 1.5, 2.])
    return dict(inertia=inertia.astype('f'), qpos=rng.normal(size=(count, 4)).astype('f'),
                qvel=rng.uniform(-.5, .5, (count, 3)).astype('f'),
                previous_qpos=np.tile(np.array([1, 0, 0, 0], 'f'), (count, 1)),
                previous_qvel=np.zeros((count, 3), 'f'), command=rng.normal(size=(count, 4)).astype('f'),
                kp=[2., 1.5, 3.], kd=[.75, 1., .5], timestep=(8 + rows % 5).astype('f') / 64,
                velocity_max=1.5, acceleration_max=4., qfrc_applied=rng.normal(size=(count, 3)).astype('f'))


def _compare(launch, inputs, state=None):
    from neuron_sim.actuation.pd.pd_rotation_slew import kernel

    expected = reference.step(**inputs)
    dynamic = inputs.copy()
    if state is not None:
        dynamic.update(previous_qpos=state['history_qpos'], previous_qvel=state['history_qvel'])
    actual = launch(dynamic)
    worst = {}
    for name, want in zip(kernel.BINDING.writes, (*expected[:7], *expected.history), strict=True):
        got = actual[name]
        assert got.shape == want.shape
        if name == 'valid':
            np.testing.assert_array_equal(got, want)
            continue
        assert got.dtype == want.dtype == np.float32
        ratio = np.abs(got.astype(float) - want) / ((1 + np.abs(want.astype(float))) * _BOUND)
        worst[name] = ratio.max().item()
        assert worst[name] <= 1, (name, worst, np.unravel_index(ratio.argmax(), ratio.shape))
    for suffix in ('qpos', 'qvel'):
        target, history = actual['target_' + suffix], actual['history_' + suffix]
        assert not np.shares_memory(target, history)
        np.testing.assert_array_equal(target, history)
    np.testing.assert_array_equal(actual['actuator_force'][~expected.valid], 0)
    inputs['previous_qpos'], inputs['previous_qvel'] = expected.history
    return actual


def test_short_arc_signs(launch):
    inputs = _inputs(8)
    commands = [[1., -2, 2, 1], [1e-5, -2, 2, 1], [0., -2, 2, 1], [-1e-5, -2, 2, 1]]
    inputs['command'][::2] = commands
    inputs['command'][1::2] = -inputs['command'][::2]
    inputs['qpos'][1::2] = -inputs['qpos'][::2]
    inputs['timestep'] = .125
    result = _compare(launch, inputs)
    for name in ('target_qpos', 'target_qvel', 'rotation_error'):
        np.testing.assert_array_equal(result[name][::2], result[name][1::2])
    assert result['target_qvel'][4, 0] > 0 > result['target_qvel'][2, 0]


def test_local_frame(launch):
    inputs = _inputs(1)
    inputs.update(qpos=[1, 0, 0, 1], previous_qpos=[1, 0, 0, 1], command=[1, 1, -1, 1],
                  qvel=0, kp=0, kd=1, qfrc_applied=0, inertia=np.eye(3, dtype='f')[None])
    result = _compare(launch, inputs)
    np.testing.assert_allclose(result['target_qvel'], [[.5, 0, 0]], atol=_BOUND, rtol=_BOUND)
    np.testing.assert_allclose(result['actuator_force'], [[0, -.5 / 1.125, 0]], atol=_BOUND, rtol=_BOUND)


def test_discrete_braking(launch):
    inputs = _inputs(7)
    half = np.array([0., 1e-8, .03125, .1, .125, .25, .8], 'f') / 2
    inputs['command'][:, 0] = -np.cos(half)
    inputs['command'][:, 2] = -np.sin(half)
    inputs['command'][:, [1, 3]] = 0
    inputs.update(timestep=.125, previous_qvel=[0, .375, 0])
    result = _compare(launch, inputs)
    assert result['target_qvel'][3, 1] == pytest.approx(.65, abs=_BOUND)
    np.testing.assert_array_equal(result['target_qvel'][0], 0)


def test_half_turn_arrival(launch):
    inputs = _inputs(2)
    inputs.update(qpos=[1, 0, 0, 0], command=[[0, -2, 2, 1], [0, 2, -2, -1]],
                  timestep=.125, velocity_max=32, acceleration_max=256)
    result = _compare(launch, inputs)
    assert np.all(result['target_qpos'][:, 1] > 0)
    np.testing.assert_array_equal(result['target_qpos'][0], result['target_qpos'][1])


def test_zero_limits_and_disabled_axes(launch):
    inputs = _inputs(3)
    inputs.update(velocity_max=[0, 1, 1], acceleration_max=[1, 0, 0],
                  enabled=[[False] * 3, [True, False, True], [True] * 3], force_min=.25, force_max=.25)
    inputs['previous_qvel'][2] = [.5, -.25, 0]
    previous = inputs['previous_qvel'].copy()
    result = _compare(launch, inputs)
    np.testing.assert_array_equal(result['target_qvel'], previous)
    np.testing.assert_array_equal(result['target_qpos'][:2], [[1, 0, 0, 0]] * 2)
    np.testing.assert_array_equal(result['actuator_force'], np.asarray(inputs['enabled']) * .25)


def test_speed_cap_and_reversal(launch):
    inputs = _inputs(4)
    inputs.update(timestep=.125, acceleration_max=[4, 4, 32, 32], velocity_max=1.5,
                  previous_qvel=[[1.5, 0, 0], [-1.5, 0, 0], [0, 0, 0], [0, 0, 0]],
                  command=[[1, -1, 0, 0], [1, 1, 0, 0], [1, 3, 4, 0], [-1, -3, -4, 0]])
    inputs['previous_qpos'][3] *= -1
    result = _compare(launch, inputs)
    np.testing.assert_allclose(result['target_qvel'], [[1, 0, 0], [-1, 0, 0], [.9, 1.2, 0], [.9, 1.2, 0]],
                               atol=_BOUND, rtol=_BOUND)
    np.testing.assert_array_equal(result['target_qpos'][2], -result['target_qpos'][3])


def test_partial_reset_tail(launch):
    inputs = _inputs(129)
    reset = np.arange(129) % 4 == 0
    inputs.update(reset=reset, enabled=~np.eye(3, dtype=bool)[np.arange(129) % 3], force_min=-.3, force_max=.5)
    inputs['qpos'][reset] = [0, 0, -1, 0]
    inputs['previous_qpos'][reset] = np.nan
    inputs['previous_qvel'][reset] = np.inf
    inputs['command'][reset] = np.nan
    result = _compare(launch, inputs)
    np.testing.assert_array_equal(result['target_qpos'][reset], inputs['qpos'][reset])
    np.testing.assert_array_equal(result['target_qvel'][reset], 0)
    np.testing.assert_array_equal(result['rotation_error'][reset], 0)


def test_turns(launch):
    inputs = _inputs(7)
    inputs['previous_qpos'][:] = [1, 2, 0, -1]
    inputs['previous_qvel'][:] = [.25, -.5, .5]
    inputs.update(velocity_max=np.linspace(1., 2., 7, dtype='f'), acceleration_max=np.arange(4, 11, dtype='f'))
    state = None
    for index, goal in enumerate(([2, 1, 3, -1], [2, -3, 2, -1], [-2, 3, -2, 1], [1, 0, -2, 3])):
        inputs['command'][:] = goal
        inputs['qpos'][1::2] = [1, index, 0, -1]
        inputs['reset'] = (index == 2) & (np.arange(7) % 3 == 0)
        state = _compare(launch, inputs, state)
