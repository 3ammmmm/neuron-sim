"""Integer encoder trajectories and an independent force-space solve, then the same raw encoder trajectories run
through both NKI execution levels."""

import subprocess
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.pd_encoder_unwrap import reference as encoder
from neuron_sim.actuation.pd.pd_encoder_unwrap import reference
from tests.support.chip_probe import resources

equal = np.testing.assert_array_equal


def _inputs(dtype, size=1):
    return dict(modulus=[16, 15], direction=[1, -1], zero=[3, 7], speed_min=-0.49, speed_max=0.49,
                inertia=np.tile(np.array([[3, 1], [1, 2]], dtype), (size, 1, 1)), target_qpos=[1, -2],
                target_qvel=[-1, 2], kp=[2, 3], kd=[1, 0.5], qfrc_applied=[0.75, -1.25],
                timestep=(1 + np.arange(size, dtype=dtype) % 3) / 32, force_min=[-4, -5], force_max=[6, 7])


def _check(actual, expected, dtype):
    assert actual.dtype == dtype
    reference = np.asarray(expected, np.float64)
    assert actual.shape == reference.shape
    ratio = np.abs(actual.astype(np.float64) - reference) / (16 * np.finfo(dtype).eps * (1 + np.abs(reference)))
    assert np.max(ratio) <= 1, ratio
    return np.max(ratio)


def _feedback(result, inputs, position, velocity, valid):
    dtype = inputs['inertia'].dtype
    active = valid & inputs.get('enabled', True)
    expected = []
    for row, matrix in enumerate(inputs['inertia']):
        inverse = np.linalg.inv(matrix.astype(np.float64))
        load = np.array(inputs['qfrc_applied'], np.float64)
        duration = float(inputs['timestep'][row])
        free_velocity = velocity[row] + duration * (inverse @ load)
        free_position = position[row] + duration * free_velocity
        spring = np.diag(inputs['kp'] * active[row])
        damper = np.diag(inputs['kd'] * active[row])
        request = spring @ (inputs['target_qpos'] - free_position) + damper @ (inputs['target_qvel'] - free_velocity)
        response = np.eye(2) + (duration**2 * spring + duration * damper) @ inverse
        raw = np.linalg.solve(response, request)
        force = np.where(active[row], np.clip(raw, inputs['force_min'], inputs['force_max']), 0)
        expected.append((raw, force, np.linalg.solve(matrix.astype(np.float64), load + force)))
    raw, force, acceleration = np.stack(expected, axis=1)
    fixed = ~active | (raw != force)
    equal(result.actuator_force[fixed], force[fixed])
    equal(result.unlimited_force[~active], 0)
    equal(result.velocity_valid, valid)
    return max(_check(actual, reference, dtype) for actual, reference in zip(
        (result.qpos, result.qvel, result.unlimited_force, result.actuator_force, result.qacc),
        (position, velocity, raw, force, acceleration), strict=True))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('size', [1, 7, 129])
@pytest.mark.parametrize('sign', [-1, 1])
def test_integer_trajectory(dtype, size, sign):
    inputs = _inputs(dtype, size)
    rows = np.arange(size)
    total = np.column_stack(((rows + 14) % 16, (rows + 1) % 15))
    now = np.zeros(size, dtype)
    state = None
    peak = 0
    for frame in range(13):
        elapsed = (4 + (rows + frame) % 4) / 8
        increment = sign * np.column_stack((3 + rows % 2, -3 - rows % 2)) if frame else np.zeros_like(total)
        elapsed = np.where(np.abs(increment[:, 0]) == 4, 0.75, elapsed)
        total += increment
        now += elapsed
        count = total % [16, 15]
        result = encoder.step(count, now, state=state, **inputs)
        state = result.state
        equal(state.turns, total // [16, 15])
        equal(state.count, count)
        equal(state.time, np.repeat(now[:, None], 2, axis=1))
        equal(state.valid, True)
        equal(result.position_valid, True)
        equal(result.ambiguous | result.infeasible | state.lost, False)
        position = (total - [3, 7]) * [1, -1] * (2 * np.pi) / [16, 15]
        velocity = increment * [1, -1] * (2 * np.pi) / [16, 15] / elapsed[:, None]
        peak = max(peak, _feedback(result, inputs, position, velocity, np.full(count.shape, frame > 0)))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('bounds', 'ticks'), [((2.1, 2.4), [36, -34]), ((-2.4, -2.1), [-36, 34]),
                                                ((0.4, 0.6), [8, -7]), ((-0.6, -0.4), [-8, 8])])
def test_unique_signed_interval(dtype, bounds, ticks):
    inputs = _inputs(dtype)
    inputs.update(speed_min=bounds[0], speed_max=bounds[1])
    start = np.array([[12, 1]])
    first = encoder.step(start, np.array([0], dtype), **inputs)
    end = start + ticks
    result = encoder.step(end % [16, 15], np.array([1], dtype), state=first.state, **inputs)
    equal(result.state.turns, end // [16, 15])
    scale = 2 * np.pi / np.array([16, -15])
    _feedback(result, inputs, (end - [3, 7]) * scale, np.array([ticks]) * scale, np.ones((1, 2), bool))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('code', 'speed', 'ambiguous'), [(8, 0.5, True), (1, 1.1, True), (0, 2.5, True),
                                                          (5, 0.25, False), (8, 0.49, False)])
def test_lost_until_rezero(dtype, code, speed, ambiguous):
    inputs = _inputs(dtype)
    inputs.update(speed_min=[-speed, -0.3], speed_max=[speed, 0.3], force_min=[1, -2])
    first = encoder.step([[0, 7]], np.array([0], dtype), **inputs)
    result = encoder.step([[code, 6]], np.array([1], dtype), state=first.state, **inputs)
    equal(result.ambiguous, [[ambiguous, False]])
    equal(result.infeasible, [[not ambiguous, False]])
    equal(result.position_valid, [[False, True]])
    equal(result.state.lost, [[True, False]])
    expected = np.array([[0, 2 * np.pi / 15]])
    _feedback(result, inputs, expected, expected, np.array([[False, True]]))
    later = encoder.step([[0, 5]], np.array([2], dtype), state=result.state, **inputs)
    equal(later.state.valid, [[False, True]])
    equal(later.actuator_force[0, 0], 0)
    reset = encoder.step([[12, 4]], np.array([3], dtype), state=later.state, rezero=[True, False], **inputs)
    equal(reset.position_valid, True)
    equal(reset.velocity_valid, [[False, True]])
    equal(reset.qpos[0, 0], 0)
    equal(reset.state.zero, [[12, 7]])
    equal(reset.actuator_force[0, 0], 0)
    resumed = encoder.step([[13, 4]], np.array([3.25], dtype), state=reset.state, **inputs)
    _check(resumed.qpos, [[np.pi / 8, 2 * np.pi / 5]], dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_dropped_frames_and_local_reset(dtype):
    inputs = _inputs(dtype, 129)
    inputs.update(enabled=[True, False])
    count = np.tile([15, 1], (129, 1))
    now = np.ones(129, dtype)
    first = encoder.step(count, now, **inputs)
    snapshot = [field.copy() for field in first.state]
    reset = np.zeros_like(count, bool)
    reset[128, 1] = True
    gap = encoder.step(count, now + 0.25, missing=True, rezero=reset, state=first.state, **inputs)
    equal(gap.state.valid, ~reset)
    equal(gap.actuator_force, 0)
    equal(gap.velocity_valid | gap.position_valid, False)
    for field, saved in zip(first.state, snapshot, strict=True):
        equal(field, saved)
    now += 0.75
    now[1] = 4
    now[2:6] = [1, 0, np.nan, np.inf]
    count[:] = [1, 14]
    count[6] = [-1, 15]
    result = encoder.step(count, now, state=gap.state, **inputs)
    valid = np.ones_like(count, bool)
    valid[1:7] = False
    equal(result.position_valid, valid)
    equal(result.ambiguous, np.repeat((np.arange(129) == 1)[:, None], 2, axis=1))
    equal(result.state.time[2:7], 1)
    equal(result.state.count[2:7], np.tile([15, 1], (5, 1)))
    equal(result.state.zero[128], [3, 14])
    valid[128, 1] = False
    position = valid * np.array([14 / 16, 8 / 15]) * (2 * np.pi)
    velocity = valid * np.array([2 / 16, 2 / 15]) * (2 * np.pi / 0.75)
    _feedback(result, inputs, position, velocity, valid)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_large_turns_small_velocity(dtype):
    inputs = _inputs(dtype)
    first = encoder.step([[15, 0]], np.array([0], dtype), **inputs)
    first.state.turns[:] = [2**28, -(2**28)]
    result = encoder.step([[0, 14]], np.array([0.5], dtype), state=first.state, **inputs)
    equal(result.state.turns, [[2**28 + 1, -(2**28) - 1]])
    _check(result.qvel, [[np.pi / 4, 4 * np.pi / 15]], dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_enumerated_wraps(dtype):
    starts, ends, widths = np.indices((9, 9, 4)).reshape(3, -1)
    size = len(starts)
    inputs = _inputs(dtype, size)
    lower = np.array([-0.35, -0.8, 1.15, -2.3])[widths, None]
    upper = np.array([0.35, 0.65, 1.8, -1.2])[widths, None]
    inputs.update(modulus=9, speed_min=lower, speed_max=upper)
    first = encoder.step(np.column_stack((starts, starts)), np.zeros(size, dtype), **inputs)
    result = encoder.step(np.column_stack((ends, ends)), np.ones(size, dtype), state=first.state, **inputs)
    turns = np.zeros((size, 2), np.int64)
    velocity = np.zeros((size, 2))
    matches = np.zeros_like(turns)
    for row in range(size):
        for axis, sign in enumerate((1, -1)):
            candidates = []
            for wraps in range(-4, 5):
                rate = sign * (ends[row] + 9 * wraps - starts[row]) / 9
                if lower[row, 0] <= rate <= upper[row, 0]:
                    candidates.append((wraps, rate * 2 * np.pi))
            matches[row, axis] = len(candidates)
            if len(candidates) == 1:
                turns[row, axis], velocity[row, axis] = candidates[0]
    equal(result.state.turns, turns)
    equal(result.velocity_valid, matches == 1)
    equal(result.ambiguous, matches > 1)
    equal(result.infeasible, matches == 0)
    equal(result.actuator_force[matches != 1], 0)
    _check(result.qvel, velocity, dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('change', [dict(direction=0), dict(modulus=1), dict(zero=15), dict(speed_min=1),
                                    dict(speed_max=np.inf), dict(missing=1)])
def test_configuration(dtype, change):
    with pytest.raises(ValueError):
        encoder.step([[0, 0]], np.array([0], dtype), **(_inputs(dtype) | change))


def _compiled(kernel, folder):
    from nki import _config

    from neuron_sim.actuation.pd.pd_encoder_unwrap import kernel as device
    from tests.support import compiled

    compile_trn2 = compiled.namespace()['compile_trn2']
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    work = folder / 'sg00'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]
    graph = None

    def launch(*args):
        nonlocal graph
        if graph is None:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= 212984
            assert stats['instructions']['DMA'] == kernel.instructions['DMA']
            graph, = work.glob('bir_debug.*after-hbm_usage*.json')
        else:
            for name, value in zip(kernel.reads, args, strict=True):
                np.save(work / f'{name}.npy', value)
            for path in paths:
                path.unlink()
            subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                            '--enable-check-outputs=false', f'--program-dir={folder}',
                            f'--act-root-json={tables}'], cwd=work, check=True)
            outputs = tuple(np.load(path) for path in paths)
        for name, value in zip(kernel.writes, outputs, strict=True):
            if name in device._BITS:
                assert value.dtype == np.int32 and ((value == 0) | (value == 1)).all()
        return outputs

    return launch


@pytest.fixture(scope='module')
def programs(tmp_path_factory):
    from neuron_sim.actuation.pd.pd_encoder_unwrap import kernel as device

    cache = {}

    def get(nv):
        if nv not in cache:
            kernel = device.build(nv=nv)
            kernel.simulate_batch = _compiled(kernel, tmp_path_factory.mktemp(f'encoder{nv}'))
            cache[nv] = kernel
        return cache[nv]

    return get


def _compare(actual, expected, inputs):
    for got, want in zip(actual.state, expected.state, strict=True):
        equal(got, want, strict=True)
    peak = 0.
    for name in expected._fields[:-1]:
        got, want = getattr(actual, name), getattr(expected, name)
        if want.dtype == bool:
            equal(got, want, strict=True)
            continue
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        want = want.astype(np.float64)
        ratio = np.abs(got - want) / (16 * np.finfo(np.float32).eps * (np.abs(want) + 1))
        assert np.max(ratio) <= 1, (name, np.max(ratio), np.unravel_index(ratio.argmax(), ratio.shape))
        peak = max(peak, np.max(ratio))
    off = ~(expected.velocity_valid & inputs.get('enabled', True))
    fixed = off | (expected.unlimited_force != expected.actuator_force)
    equal(actual.actuator_force[fixed], expected.actuator_force[fixed])
    equal(actual.unlimited_force[off], 0)
    equal(actual.qpos[~expected.position_valid], 0)
    equal(actual.qvel[~expected.velocity_valid], 0)
    return peak


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def trajectory(request, programs):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_encoder_unwrap import kernel as device

    kernel = None
    history = expected_history = None
    peak = 0.

    def frame(count, time, *, initial_turns=None, **inputs):
        nonlocal kernel, history, expected_history, peak
        count = np.asarray(count)
        now = np.broadcast_to(np.asarray(time, np.float32), count.shape[:1])
        if initial_turns is not None:
            history.turns[:] = initial_turns
            expected_history.turns[:] = initial_turns
        expected = reference.step(count, now, state=expected_history, **inputs)
        compiled = request.param == 'trn2'
        with nullcontext() if compiled else _testing.simulator_only():
            if kernel is None:
                kernel = programs(count.shape[1]) if compiled else device.build(nv=count.shape[1])
                assert kernel.sbuf_peak <= 212984
            data = device.bind(count, now, state=history, **inputs)
            result = device.unpack(kernel.simulate(data))
        peak = max(peak, _compare(result, expected, inputs))
        history, expected_history = result.state, expected.state
        return result

    yield frame


@pytest.mark.parametrize('size,sign', [(1, 1), (7, -1), (129, 1)])
def test_wraps(trajectory, size, sign):
    rows = np.arange(size)
    inputs = _inputs(np.float32, size)
    total = np.tile([15, 0] if sign > 0 else [0, 14], (size, 1))
    now = np.zeros(size, np.float32)
    first = trajectory(total, now, **inputs)
    equal(first.velocity_valid, False)
    for index in range(3):
        increment = sign * (1 + (rows + index) % 3)
        total += np.column_stack((increment, -increment))
        now += .5 + (rows + index) % 3 / 8
        result = trajectory(total % [16, 15], now, **inputs)
        equal(result.state.turns, total // [16, 15])
        equal(result.velocity_valid, True)
        equal(np.sign(result.qvel), sign)


def test_lost_and_local_restart(trajectory):
    inputs = _inputs(np.float32)
    inputs.update(force_min=[1, -2], speed_min=[-.55, -.1], speed_max=[.55, .1])
    trajectory([[0, 7]], 0, **inputs)
    lost = trajectory([[8, 11]], 1, **inputs)
    equal(lost.ambiguous, [[True, False]])
    equal(lost.infeasible, [[False, True]])
    equal(trajectory([[0, 7]], 2, **inputs).state.lost, True)
    gap = trajectory([[0, 7]], 3, missing=True, rezero=[True, False], **inputs)
    equal(gap.state.zero, [[-1, 7]])
    restart = trajectory([[12, 4]], 4, **inputs)
    equal(restart.state.zero, [[12, 7]])
    equal(restart.qpos, 0)
    equal(trajectory([[13, 4]], 4.25, **inputs).velocity_valid, [[True, False]])


def test_gaps_and_stale_time(trajectory):
    size = 129
    inputs = _inputs(np.float32, size)
    inputs.update(enabled=[True, False])
    trajectory(np.tile([15, 1], (size, 1)), 1, **inputs)
    reset = np.zeros((size, 2), bool)
    reset[-1, 1] = True
    trajectory(np.tile([0, 0], (size, 1)), 1.25, missing=True, rezero=reset, **inputs)
    now = np.full(size, 1.75, np.float32)
    now[1:6] = [4, 1, 0, np.nan, np.inf]
    count = np.tile([1, 14], (size, 1))
    count[6] = [-1, 15]
    count[7] = [2**40, -(2**40)]
    result = trajectory(count, now, **inputs)
    equal(result.state.time[2:8], 1)
    equal(result.ambiguous[1], True)
    equal(result.state.zero[-1], [3, 14])
    equal(result.velocity_valid[-1], [True, False])


def test_signed_multiple_turns(trajectory):
    inputs = _inputs(np.float32)
    inputs.update(speed_min=[2.1, -3.1], speed_max=[2.4, -2.8], force_min=-100, force_max=100)
    trajectory([[14, 1]], 0, **inputs)
    result = trajectory([[2, 2]], 1, **inputs)
    equal(result.state.turns, [[3, 3]])
    equal(np.sign(result.qvel), [[1, -1]])


def test_large_carries(trajectory):
    inputs = _inputs(np.float32, 4)
    trajectory(np.tile([15, 0], (4, 1)), 0, **inputs)
    turns = np.array([2**16, 2**28, 2**32, 2**48])
    start = np.column_stack((turns - 1, -turns))
    result = trajectory(np.tile([0, 14], (4, 1)), .5, initial_turns=start, **inputs)
    equal(result.state.turns, np.column_stack((turns, -turns - 1)))


def test_enumeration(trajectory):
    starts, ends, indices = np.indices((9, 9, 4)).reshape(3, -1)
    inputs = _inputs(np.float32, len(starts))
    low = np.array([-.35, -.8, 1.15, -2.3])[indices, None]
    high = np.array([.35, .65, 1.8, -1.2])[indices, None]
    inputs.update(modulus=9, speed_min=low, speed_max=high)
    trajectory(np.column_stack((starts, starts)), 0, **inputs)
    result = trajectory(np.column_stack((ends, ends)), 1, **inputs)
    candidates = np.arange(-4, 5)
    rate = ((ends - starts)[:, None, None] + 9 * candidates) * np.array([[1], [-1]]) / 9
    feasible = (rate >= low[:, :, None]) & (rate <= high[:, :, None])
    matches = feasible.sum(axis=2)
    equal(result.velocity_valid, matches == 1)
    equal(result.state.turns, np.where(matches == 1, (feasible * candidates).sum(axis=2), 0))


def test_closed_endpoints(trajectory):
    inputs = dict(modulus=2, direction=1, zero=0, speed_min=[[-.5], [-.5], [4194304]],
                  speed_max=[[-.5], [.5], [4194304]], inertia=np.ones((3, 1, 1), np.float32),
                  target_qpos=0, target_qvel=0, kp=2, kd=1, qfrc_applied=.75, timestep=.125,
                  force_min=-10, force_max=10)
    trajectory([[0], [0], [1]], 0, **inputs)
    result = trajectory([[1], [1], [1]], 1, **inputs)
    equal(result.state.turns[:, 0], [-1, 0, 4194304])
    equal(result.ambiguous[:, 0], [False, True, False])


@pytest.mark.parametrize('mode', ['partial', 'disabled', 'unclipped'])
def test_coupled_response(trajectory, mode):
    matrix = np.array([[3, .5, -.25], [.5, 2, .25], [-.25, .25, 4]], np.float32)
    inputs = dict(modulus=[128, 37, 64], direction=[-1, 1, 1], zero=[5, 3, 7], speed_min=-.45, speed_max=.45,
                  inertia=np.tile(matrix, (7, 1, 1)), target_qpos=[.75, 2, -1], target_qvel=[.5, -1, .25],
                  kp=[3, 1, 2], kd=[.5, .75, .5], qfrc_applied=[.25, -1, .5], timestep=.125,
                  force_min=-1., force_max=1.)
    if mode == 'disabled':
        inputs.update(enabled=False, force_min=.5)
    elif mode == 'unclipped':
        inputs.update(force_min=-np.inf, force_max=np.inf)
    else:
        inputs.update(enabled=[True, False, True])
    trajectory(np.tile([127, 3, 0], (7, 1)), 0, **inputs)
    count = np.tile([1, 4, 63], (7, 1))
    count[1, 0] = 128
    count[2, 1] = -1
    missing = np.eye(7, 3, dtype=bool)
    result = trajectory(count, .25, missing=missing, **inputs)
    equal(result.velocity_valid[:3], [[False, True, True], [False, False, True], [True, False, False]])
    if mode == 'disabled':
        equal(result.actuator_force, 0)
    elif mode == 'unclipped':
        equal(result.actuator_force, result.unlimited_force)
    else:
        equal(result.actuator_force[3:, :2], np.tile([1, 0], (4, 1)))
        equal(result.actuator_force[3:, 2], result.unlimited_force[3:, 2])
        assert np.all((-1 < result.actuator_force[3:, 2]) & (result.actuator_force[3:, 2] < 0))
