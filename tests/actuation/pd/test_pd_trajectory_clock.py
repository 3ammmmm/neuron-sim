"""Scalar clock integrals, analytic splines and independent momentum balances.

Feed each backend its own history and rebind the same physical program.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.actuation.pd.pd_trajectory_clock import reference as pd_trajectory_clock
from neuron_sim.actuation.pd.pd_trajectory_clock import reference as numpy_ref
from tests.support.chip_probe import resources


def _path(time):
    first = max(time - 0.25, 0.)
    second = max(time - 0.75, 0.)
    return (np.array([0.5 + time - first**2 + second**3, time**2 - 0.5 - first**3 + second**2]),
            np.array([1 - 2 * first + 3 * second**2, 2 * time - 3 * first**2 + 2 * second]))


def _clock(previous, dt, speed, pause, reset):
    physical, cursor, rate, _ = previous
    if reset:
        return 0., 0., 0., False
    if pause:
        return physical + dt, cursor, 0., True
    gap = abs(speed - rate)
    remaining = max(0., gap - 4 * dt)
    direction = 1 if speed > rate else -1
    cursor += speed * dt - direction * (gap**2 - remaining**2) / 8
    if cursor >= 1.75:
        return physical + dt, 1.75, 0., False
    return physical + dt, cursor, speed - direction * remaining, False


def _response(clock, mass, position, velocity, dt, enabled):
    target, tangent = _path(clock[1])
    desired = tangent * clock[2]
    load = np.array([0.5, -0.25])
    stiffness = np.diag([2., 3.] * enabled)
    damping = np.diag([1., 2.] * enabled)
    identity = np.eye(2)
    zero = np.zeros((2, 2))
    matrix = np.block([[identity, -dt * identity, zero],
                       [zero, mass, -dt * identity],
                       [stiffness, damping, identity]])
    rhs = np.concatenate((position, mass @ velocity + dt * load, stiffness @ target + damping @ desired))
    raw = np.linalg.solve(matrix, rhs)[-2:]
    force = np.clip(raw, [-1., -2.], [1.5, 1.])
    acceleration = np.linalg.solve(mass, load + force)
    velocity = velocity + dt * acceleration
    return target, desired, raw, force, acceleration, velocity, position + dt * velocity


def _run(dtype, count, commands):
    rows = np.arange(count)
    keys = [0., 0.25, 0.75, 1.75]
    positions, velocities = np.stack([_path(time) for time in keys], axis=1)
    mass = np.array([[3., 0.5], [0.5, 2.]]) * (1 + rows[:, None, None] % 3 / 4)
    enabled = np.column_stack((rows % 5 != 2, rows % 4 != 1))
    dt = (2 + rows % 2) / 16
    qpos = np.zeros((count, 2), dtype=dtype)
    qvel = np.tile(np.array([-0.25, 0.5], dtype=dtype), (count, 1))
    clocks = [(0., 0., 0., False)] * count
    state = None
    last_target = np.broadcast_to(positions[0], qpos.shape)
    maximum = 0.
    for speed, pause, reset in commands:
        speed, pause, reset = (np.broadcast_to(value, (count,)) for value in (speed, pause, reset))
        clocks = [_clock(clocks[row], dt[row], speed[row], pause[row], reset[row]) for row in rows]
        expected = np.stack([_response(clocks[row], mass[row], qpos[row].astype(float),
                                       qvel[row].astype(float), dt[row], enabled[row]) for row in rows], axis=1)
        previous = None if state is None else np.stack(state)
        result = pd_trajectory_clock.step(
            mass.astype(dtype), qpos, qvel, keys, positions, velocities, [2, 3], [1, 2], dt,
            state=state, pause=pause, reset=reset, speed=speed, slew=4, enabled=enabled,
            force_min=[-1, -2], force_max=[1.5, 1], qfrc_applied=[0.5, -0.25],
        )
        if previous is not None:
            np.testing.assert_array_equal(np.stack(state), previous)
        state = result.state
        for actual, reference in zip(state, zip(*clocks, strict=True), strict=True):
            assert actual.dtype == (bool if actual is state.paused else dtype)
            np.testing.assert_array_equal(actual, reference)
        assert all(value.dtype == dtype for value in result[1:])
        ratio = np.abs(np.stack(result[1:]) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
        assert ratio.max() <= 1, ratio.max(axis=(1, 2))
        maximum = max(maximum, ratio.max())
        held = state.rate == 0
        np.testing.assert_array_equal(result.target_qvel[held], 0)
        endpoint = (state.target_time == 0) | (state.target_time == keys[-1])
        np.testing.assert_array_equal(result.target_qpos[endpoint], expected[0, endpoint])
        clipped = (expected[2] != expected[3]) | ~enabled
        np.testing.assert_array_equal(result.actuator_force[clipped], expected[3, clipped])
        if np.any(pause & ~reset):
            frozen = pause & ~reset
            np.testing.assert_array_equal(result.target_qpos[frozen], last_target[frozen])
            assert np.any(result.qpos[frozen] != qpos[frozen])
        last_target = result.target_qpos
        qpos, qvel = result.qpos, result.qvel
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('schedule', [
    [1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, None, None, None, None, 1, 1, 1],
    [None, None, 2, None, 2, None, 2, 2, 2, 2],
    [1, 1, 1, None, 2, 2, 2, 2, 2],
    [2, 2, 2, 0.25, 0.25, 0.25, 0, 0, 0.75],
    [0.25, 0.5, 0.75, 1.125, 1.25, 1, 0.125],
    [2, 2, 2, 2, 2, None, None, 0.5, 0.5, 0.5],
])
def test_piecewise_playback(dtype, schedule):
    _run(dtype, 1, [(3 if value is None else value, value is None, False) for value in schedule])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_endpoint_and_repeated_hold(dtype):
    result = _run(dtype, 1, [(3, False, False)] * 10 + [(1, True, False), (2, False, False)])
    np.testing.assert_array_equal(result.state.target_time, [1.75])
    np.testing.assert_array_equal(result.state.time, [1.5])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_resume_at_knot(dtype):
    commands = [(2, False, False)] * 2 + [(1, False, False), (2, True, False), (2, False, False)]
    result = _run(dtype, 1, commands)
    np.testing.assert_array_equal(result.state.target_time, [0.25 + 1 / 32])
    np.testing.assert_array_equal(result.state.rate, [0.5])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [7, 129])
def test_asynchronous_resets(dtype, count):
    rows = np.arange(count)
    commands = [((rows % 7 + 1) / 4, (rows + tick) % 9 < 2, (rows + 2 * tick) % 13 == 0)
                for tick in range(16)]
    commands.extend([(1, True, rows == count - 1)] * 2)
    result = _run(dtype, count, commands)
    np.testing.assert_array_equal(result.state.paused, rows != count - 1)
    assert result.state.time[-1] == 0


def _inputs(count):
    rows = np.arange(count)
    mass = np.array([[3, .5], [.5, 2]], np.float32) * (1 + rows[:, None, None] % 3 / 4)
    return dict(inertia=mass.astype(np.float32), qpos=np.zeros((count, 2), np.float32), qvel=[-.25, .5],
                key_time=[-.25, 0, .5, 1.5], key_qpos=[[.5, -.5], [.75, .125], [-.5, .5], [1., -.25]],
                key_qvel=[[1, 0], [-.5, 1.5], [.25, -1.], [1., 2.]], kp=[2, 3], kd=[1, 2],
                timestep=(2 + rows % 2) / 16, slew=4, qfrc_applied=[.5, -.25],
                enabled=np.column_stack((rows % 5 != 2, rows % 4 != 1)), force_min=[-1, -2], force_max=[1.5, 1])


def _compile(program, data, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled

    compile_trn2 = compiled.namespace()['compile_trn2']
    initial = next(program.batches(data))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(program.function, *initial, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA']
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(*batch):
        for name, array in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', array)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, timeout=30, check=True)
        return tuple(np.load(path) for path in paths)

    for actual, expected in zip(replay(*initial), first, strict=True):
        assert_array_equal(actual, expected, strict=True)
    return replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_trajectory_clock import kernel

    spec, data = kernel.bind(**_inputs(7))
    program = kernel.build(spec)
    launch = program.simulate_batch
    if request.param == 'trn2':
        launch = _compile(program, data, tmp_path_factory.mktemp('clock'))

    def checked(*batch):
        outputs = launch(*batch)
        for name, value in zip(program.writes, outputs, strict=True):
            if name in ('next_paused', 'failed'):
                assert value.dtype == np.int32 and np.isin(value, [0, 1]).all()
            else:
                assert value.dtype == np.float32
        return outputs

    def execute(inputs):
        shape, frame = kernel.bind(**inputs)
        assert shape == spec and kernel.build(spec) is program
        with patch.object(program, 'simulate_batch', side_effect=checked) as calls:
            if request.param == 'nki':
                with _testing.simulator_only():
                    result, info = _conv.run_segment(spec, frame, kernel.BINDING.segment)
                assert info['executed'] == 'simulator'
            else:
                result = program.simulate(frame)
            assert calls.call_count == (frame.nenv + 127) // 128
        return kernel.unpack(result)

    return execute


def _check(actual, expected, inputs):
    from neuron_sim.actuation.pd.pd_trajectory_clock import kernel

    worst = absolute = 0.
    names = kernel.BINDING.writes[:-1]
    for name, value, target in zip(names, (*actual.state, *actual[1:]), (*expected.state, *expected[1:]), strict=True):
        assert value.dtype == target.dtype and value.shape == target.shape
        if name == 'next_paused':
            assert_array_equal(value, target)
            continue
        assert np.isfinite(value).all() and np.isfinite(target).all()
        error = np.abs(value.astype(float) - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(target.astype(float))))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        worst = max(worst, ratio.max())
        absolute = max(absolute, error.max())
    stopped = expected.state.rate == 0
    assert_array_equal(actual.state.rate[stopped], 0)
    assert_array_equal(actual.target_qvel[stopped], 0)
    assert_array_equal(actual.state.time[expected.state.time == 0], 0)
    fixed = np.isin(expected.state.target_time, inputs['key_time'])
    assert_array_equal(actual.state.target_time[fixed], expected.state.target_time[fixed])
    assert_array_equal(actual.target_qpos[fixed], expected.target_qpos[fixed])
    clamped = (expected.unlimited_force != expected.actuator_force) | ~inputs['enabled']
    assert_array_equal(actual.actuator_force[clamped], expected.actuator_force[clamped])
    return worst, absolute


@pytest.mark.simulator
@pytest.mark.parametrize('case,count,schedule', [
    ('resume', 1, [2, 2, 1, None, None, 2, 2]),
    ('speed', 7, [2, 2, 2, .25, 0, .125, 1.5]),
    ('cross', 7, [4, 4, 4, None, 1]),
    ('reset', 129, [1, 2, 2, 1, 0, 1]),
    ('rebind', 129, [1, 1, 1, 1]),
    ('history', 7, [1, None, 1, 2]),
    ('endpoint', 1, [1, 1, None]),
    ('disabled', 7, [1, None, 2]),
    ('priority', 7, [1, None, 1]),
    ('cold', 1, [None, 0, .25, 0]),
    ('reverse_slew', 7, [0, 0, .5]),
    ('new_path', 7, [1, 2, .5]),
])
def test_sequence(run, case, count, schedule):
    from neuron_sim.actuation.pd.pd_trajectory_clock import kernel

    rows = np.arange(count)
    inputs = _inputs(count)
    if case == 'cross':
        inputs.update(slew=16, timestep=.375)
    if case == 'history':
        inputs.update(state=kernel.ClockState(rows / 8, (rows - 3) / 8, 2, rows % 2 == 0),
                      force_min=[.25, -.5], force_max=[.75, -.125], slew=3.5)
    if case == 'endpoint':
        inputs.update(state=kernel.ClockState(1, 1.375, 1, False))
    if case == 'disabled':
        inputs.update(enabled=np.zeros((count, 2), bool), force_min=.25, force_max=1)
    if case == 'reverse_slew':
        inputs.update(state=kernel.ClockState(2, .125, 1.25, False), slew=rows + 1)
    if case == 'new_path':
        inputs.update(key_time=[.5, .875, 1.625, 2.5], key_qvel=np.asarray(inputs['key_qvel']) * -.5,
                      timestep=.25, force_min=-np.inf, force_max=np.inf)
    reference = inputs.copy()
    worst = absolute = 0.
    previous = None
    for frame, speed in enumerate(schedule):
        commands = dict(speed=3 if speed is None else speed, pause=speed is None)
        if case == 'priority':
            commands.update(reset=(rows % 2 == 0) & (frame == 1))
        if case == 'reset':
            commands.update(speed=(rows % 7 + speed) / 4, pause=(rows + frame) % 5 < 2,
                            reset=(rows + 2 * frame) % 13 == 0)
        if case == 'rebind':
            commands.update(key_qpos=np.asarray(inputs['key_qpos']) + .125,
                            key_time=[-.25, .125, .5 + frame / 8, 1.5], qfrc_applied=[frame / 2, -.25],
                            reset=(rows == 128) & (frame == 2))
        inputs.update(commands)
        reference.update(commands)
        expected = numpy_ref.step(**reference)
        result = run(inputs)
        ratio, error = _check(result, expected, inputs)
        worst, absolute = max(worst, ratio), max(absolute, error)
        if previous is not None:
            held = result.state.paused
            assert_array_equal(result.target_qpos[held], previous.target_qpos[held])
            if held.any():
                assert np.any(result.qpos[held] != previous.qpos[held])
        previous = result
        for args, output in ((inputs, result), (reference, expected)):
            args.update(state=output.state, qpos=output.qpos, qvel=output.qvel)


@pytest.mark.simulator
def test_nki_shapes_and_bad_inertia():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_trajectory_clock import kernel

    inputs = dict(inertia=np.eye(3, dtype=np.float32)[None], qpos=0, qvel=0, key_time=[0, 1],
                  key_qpos=[[0, 1, 2], [1, 0, 1]], key_qvel=np.ones((2, 3)), timestep=.125,
                  kp=1, kd=2, enabled=np.ones((1, 3), bool))
    with _testing.simulator_only():
        result = kernel.step(**inputs)
    _check(result, numpy_ref.step(**inputs), inputs)
    inputs['inertia'][0, 2, 2] = -1
    with pytest.raises(ValueError, match='positive definite'):
        kernel.step(**inputs)
