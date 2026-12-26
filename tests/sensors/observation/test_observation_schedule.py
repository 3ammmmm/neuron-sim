"""Check asynchronous delivery against chronological event lists.

Replay independent device and reference histories, including the physical tail batch.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sensors.observation.observation_schedule.reference import observation_schedule
from neuron_sim.sensors.observation.observation_schedule.reference import observation_schedule as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize("nenv", [1, 129])
@pytest.mark.parametrize("max_delay", [0, 1, 5])
def test_event_replay(dtype, nenv, max_delay):
    env = np.arange(nenv)
    group = np.arange(4)
    period = np.column_stack((np.ones_like(env), 2 + env % 3, 3 + env % 2, 1 + env % 4))
    phase = (env[:, None] + group) % period
    delay = np.column_stack(
        (np.full_like(env, max_delay), env % (max_delay + 1), np.zeros_like(env), np.full_like(env, max_delay // 2))
    )
    events = [[[] for _ in group] for _ in env]
    clock = env * 3
    expected = np.zeros((nenv, 4, 2), dtype)
    source = np.full((nenv, 4), -1, np.int64)
    state = None
    for tick in range(32):
        reset = {16: [nenv - 1], 21: [0], 22: [0], 25: [nenv // 2]}.get(tick, [])
        active = (env + tick) % 11 != 8
        if tick in (16, 21):
            active[reset] = tick == 16
        clock[reset] = 0
        identity = env[:, None] * 10000 + group * 100 + tick
        obs = np.stack((identity, -identity - 0.125), axis=-1).astype(dtype)
        queue = np.zeros((nenv, 4, max_delay + 1, 2), dtype)
        queued = np.full(queue.shape[:3], -1, np.int64)
        for row in env:
            if row in reset:
                events[row] = [[] for _ in group]
                expected[row] = 0
                source[row] = -1
            for col in group:
                pending = events[row][col]
                if active[row]:
                    now = int(clock[row])
                    if now in range(phase[row, col], now + 1, period[row, col]):
                        pending.append((now + int(delay[row, col]), now, obs[row, col].copy()))
                    while pending and pending[0][0] <= now:
                        _, stamp, value = pending.pop(0)
                        expected[row, col] = value
                        source[row, col] = stamp
                for _, stamp, value in pending:
                    slot = stamp % (max_delay + 1)
                    queue[row, col, slot] = value
                    queued[row, col, slot] = stamp

        obs.flags.writeable = False
        if state is not None:
            for field in state:
                field.flags.writeable = False
        state = observation_schedule(obs, clock, period, phase, delay, state, active=active, reset_ids=reset)
        for actual, ref in zip(state, (queue, queued, expected, source, source >= 0), strict=True):
            np.testing.assert_array_equal(actual, ref, strict=True)
        clock += 1


def test_simultaneous_delivery_and_hold(dtype):
    state = None
    for step, stamps in enumerate(([-1, -1, -1], [-1, -1, -1], [0, 1, 2], [0, 1, 2], [0, 1, 2], [3, 1, 2])):
        obs = np.array([[10, 20, 30]], dtype) + step
        state = observation_schedule(obs, step, [3, 4, 5], [0, 1, 2], [2, 1, 0], state)
        np.testing.assert_array_equal(state.source_step, [stamps])
        np.testing.assert_array_equal(state.valid, np.array([stamps]) >= 0)
        values = [[0, 0, 0]] if step < 2 else [[13 if step == 5 else 10, 21, 32]]
        np.testing.assert_array_equal(state.observation, values)


def test_resume_drains_overdue_before_slot_reuse(dtype):
    state = None
    for step in (0, 1, 2, 3, 4, 7):
        state = observation_schedule(np.array([[10 + step]], dtype), step, 1, 0, 3, state, active=[step != 4])
        if step in (3, 4):
            np.testing.assert_array_equal(state.observation, [[10]])
            np.testing.assert_array_equal(state.source_step, [[0]])
            np.testing.assert_array_equal(state.queued_step, [[[-1, 1, 2, 3]]])
    np.testing.assert_array_equal(state.observation, [[13]])
    np.testing.assert_array_equal(state.source_step, [[3]])
    np.testing.assert_array_equal(state.queued_step, [[[-1, -1, -1, 7]]])
    np.testing.assert_array_equal(state.queue, [[[0, 0, 0, 17]]])


def test_tail_reset_isolation(dtype):
    obs = np.arange(1, 130, dtype=dtype)[:, None]
    start = 2**40
    state = observation_schedule(obs, start, 1, 0, 1)
    state = observation_schedule(obs + 200, start + 1, 1, 0, 1, state)
    active = np.arange(129) != 128
    paused = observation_schedule(obs + 400, start + 2, 1, 0, 1, state, active=active, reset_ids=[128])
    np.testing.assert_array_equal(paused.observation[:-1], obs[:-1] + 200)
    np.testing.assert_array_equal(paused.source_step[:-1], start + 1)
    np.testing.assert_array_equal(paused.queue[:-1, :, 0], obs[:-1] + 400)
    np.testing.assert_array_equal(paused.queued_step[-1], [[-1, -1]])
    np.testing.assert_array_equal(paused.queue[-1], [[0, 0]])
    assert not paused.valid[-1, 0] and paused.source_step[-1, 0] == -1
    assert paused.observation[-1, 0] == 0
    resumed = observation_schedule(obs + 600, start + 3, 1, 0, 1, paused)
    assert not resumed.valid[-1, 0]
    np.testing.assert_array_equal(resumed.observation[:-1], obs[:-1] + 400)


@pytest.mark.parametrize(
    "change", [dict(period=0), dict(phase=2), dict(delay=-1), dict(step=0.5), dict(active=[1]), dict(reset_ids=[0.5])]
)
def test_invalid_inputs(change):
    params = dict(period=2, phase=0, delay=1, step=0)
    with pytest.raises(ValueError):
        observation_schedule(np.ones((1, 1)), **(params | change))


@pytest.fixture(scope='module', params=[1, 6])
def program(request):
    from neuron_sim.sensors.observation.observation_schedule import kernel as schedule

    return schedule.build(groups=4, width=2, capacity=request.param)


@pytest.fixture(scope='module')
def compiled(program, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime.conv import CAPACITY

    folder = tmp_path_factory.mktemp('observation_schedule')
    compiler = compiled_support.namespace()
    work = folder / 'sg00'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    command = None

    def launch(*args):
        nonlocal command
        if command is None:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, results = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                         simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= program.sbuf_peak <= CAPACITY
            assert stats['instructions']['DMA'] == program.instructions['DMA']
            graph, = work.glob('bir_debug.*after-hbm_usage*.json')
            command = [driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                       '--enable-check-outputs=false', f'--program-dir={folder}',
                       f'--act-root-json={package / "pwp/pwp_bin_trainium/act_info.json"}']
            return results
        for name, field in zip(program.reads, args, strict=True):
            np.save(work / f'{name}.npy', field)
        for path in outputs:
            path.unlink()
        subprocess.run(command, cwd=work, check=True, capture_output=True)
        return tuple(np.load(path) for path in outputs)

    return launch


def _trajectory(program, launch, nenv):
    from neuron_sim.sensors.observation.observation_schedule import kernel as schedule

    capacity = program.shapes[7][-1] // 2
    env = np.arange(nenv)
    groups = np.arange(4)
    period = np.column_stack((np.ones_like(env), 2 + env % 5, 3 + env % 2, 1 + env % 4))
    phase = (env[:, None] + groups) % period
    delay = np.column_stack((np.full_like(env, capacity - 1), env % capacity, np.zeros_like(env),
                             np.full_like(env, capacity // 2)))
    clock = env * 3 + 2**40 - 4
    if nenv > 1:
        clock[0] = 0
        clock[-1] = 2**62 - 3
        period[1, 1] = 2047
        phase[1, 1] = (clock[1] + 3) % 2047
    expected = actual = None
    rng = np.random.default_rng(125 + nenv)

    def checked(*args):
        fields = launch(*args)
        assert len(fields) == 8
        for index, field in enumerate(fields):
            assert field.dtype == (np.float32 if index in (0, 2) else np.int32)
            if index in (4, 5, 6):
                assert np.isin(field, [0, 1]).all()
        return fields

    for tick in range(17):
        ids = {9: [nenv - 1], 12: [0], 13: [0], 15: [nenv // 2]}.get(tick, [])
        active = (env + tick) % 13 != 10
        if 4 <= tick <= 6:
            active[::2] = False
        if tick == 7:
            clock[::2] += 2
        active[ids] = tick != 9
        clock[ids] = 0
        obs = rng.standard_normal((nenv, 4, 2), dtype=np.float32)
        inputs = (obs, clock, period, phase, delay)
        prior = np.full(period.shape, -1, np.int64) if expected is None else expected.source_step.copy()
        prior[ids] = -1
        expected = reference(*inputs, expected, active=active, reset_ids=ids)
        data = schedule.bind(*inputs, actual, active=active, reset_ids=ids)
        actual = schedule.advance(program, data, checked)
        sample = active[:, None] & (clock[:, None] % period == phase)
        delivery = expected.source_step > prior
        pointer = np.broadcast_to(clock[:, None] % capacity, period.shape).astype(np.int32)
        for name, got, want in zip(program.writes, actual, (*expected, sample, delivery, pointer), strict=True):
            assert_array_equal(got, want, strict=True, err_msg=f'{name} frame {tick}, K={capacity}, E={nenv}')
        clock += 1


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_level1(program, nenv):
    _trajectory(program, program.simulate_batch, nenv)


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_level2(program, compiled, nenv):
    _trajectory(program, compiled, nenv)
