"""Two independent trajectory replays, including physical tail batches.

Then hand calculations and a scalar, ID-keyed trajectory reference.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.solver.sleep.sleep_impulse_memory import reference as numpy_ref
from neuron_sim.solver.sleep.sleep_impulse_memory import reference as memory
from tests.support import compiled
from tests.support.chip_probe import resources


def _compiled(folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    work = folder / 'sg00'
    program = None

    def launch(kernel, *inputs):
        nonlocal program
        if program is None:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, result = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                                        simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            stats = resources(folder)
            counts = compiler['instruction_counts'](folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert stats['instructions']['DMA'] == len(kernel.reads) + len(kernel.writes)
            assert counts['ACTIVATE'] and counts['COPY_PREDICATED'] and counts['TENSOR_TENSOR']
            program, = work.glob('bir_debug.*after-hbm_usage*.json')
            return result
        for name, value in zip(kernel.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    return launch


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request, tmp_path_factory):
    import nki

    if request.param == 'trn2':
        return _compiled(tmp_path_factory.mktemp('sleep'))

    def simulate(kernel, *inputs):
        with patch.object(nki, 'simulate', wraps=nki.simulate) as simulator:
            result = kernel.simulate_batch(*inputs)
            simulator.assert_called_once_with(kernel.function)
        return result

    return simulate


def _compare(actual, expected, exact):
    for value, reference in zip((*actual.history, *actual[1:]), (*expected.history, *expected[1:]), strict=True):
        assert value.dtype == reference.dtype and value.shape == reference.shape
        if value.dtype != np.float32:
            np.testing.assert_array_equal(value, reference)
            continue
        error = abs(value.astype(np.float64) - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (abs(reference.astype(np.float64)) + 1))
        assert ratio.max() <= 1
        np.testing.assert_array_equal(value[exact].view(np.uint32), reference[exact].view(np.uint32))


def _thresholds(result, history, ids, labels, moving, dt, selected, options):
    near = points = 0
    for env in np.flatnonzero(selected & (dt > 0) & ~options['reset']):
        clocks = {} if history is None else dict(zip(history.body_id[env], history.quiet_time[env], strict=True))
        groups = {}
        for slot in np.flatnonzero(moving[env]):
            label = labels[env, slot]
            groups.setdefault(label if label >= 0 else -1 - slot, []).append(slot)
        for slots in groups.values():
            activity = result.history.activity[env, slots].sum()
            clock = min(clocks.get(ids[env, slot], 0.) for slot in slots) + dt[env]
            for value, field in ((result.load[env, slots].sum(), 'single_limit'), (activity, 'accumulated_limit'),
                                 (activity, 'quiet_limit'), (clock, 'sleep_duration')):
                limit = np.float32(options[field])
                near += int(abs(value - limit) < 16 * np.finfo(np.float32).eps * (limit + 1))
                points += 1
    return near, points


@pytest.mark.simulator
@pytest.mark.parametrize('size', [1, 7, 129, 13])
@pytest.mark.parametrize('scenario', ['micro', 'sources', 'merge', 'commit', 'clocks'])
def test_kernel_trajectory(backend, size, scenario):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.sleep.sleep_impulse_memory import kernel as device

    env = np.arange(size)
    ids = (2**45 + env[:, None] * 10 + np.arange(4)).astype(np.int64)
    labels = np.tile([2**37, 2**37, -1, -1], (size, 1))
    moving = np.ones_like(ids, bool)
    moving[::2, 3] = False
    targets = np.tile([0, 0, 0, 1, 3], (size, 1))
    sources = np.tile([7, 7, 2**32 + 7, 7, -2], (size, 1))
    previous = reference = None
    calls = near = points = 0

    def launch(kernel, *inputs):
        nonlocal calls
        calls += 1
        assert kernel.instructions['Vector'] > 0 and 0 < kernel.sbuf_peak <= _conv.CAPACITY
        result = backend(kernel, *inputs)
        assert set(np.unique(result[2])) <= {0, 1}
        return result

    for frame in range(7 if scenario == 'micro' else 4):
        valid = np.zeros_like(targets, bool)
        impulse = np.full(targets.shape, np.nan, np.float32)
        dt = np.full(size, 0.625, np.float32) if not frame else (0.08 + env % 7 * 0.025).astype(np.float32)
        rate = (0.31 + env % 5 * 0.12 + frame * 0.09).astype(np.float32)
        reset = np.zeros(size, bool)
        selected = np.ones(size, bool)
        if scenario == 'micro' and frame:
            valid[:, 0] = True
            targets[:, 0] = frame % 2
            impulse[:, 0] = -0.72
        elif scenario == 'sources' and frame == 1:
            valid[:] = True
            valid[1::3, 0] = False
            impulse[:] = [-0.9, np.nan, 0.8, -0.94, 4.5]
            impulse[1::3, 1] = 0.36
            impulse[::2, 4] = np.nan
        elif scenario == 'merge':
            labels[:, 1] = -1 if frame < 2 else labels[:, 0]
            if frame == 1:
                valid[:, 0] = True
                impulse[:, 0] = 2.8
            if frame == 3:
                labels[:, 1] += 2**32
                moving[:, 3] = True
                rate[:] = 42
        elif scenario == 'clocks':
            dt[:] = (0.13, 0.17, 0.25, 0.19)[frame]
            labels[:, 1] = -1 if frame < 2 else labels[:, 0]
            if not frame:
                valid[:, 0] = True
                impulse[:, 0] = 0.5
            rate[:] = 8.5
        elif scenario == 'commit' and frame:
            valid[:, 0] = True
            impulse[:, 0] = 0.65 + env % 4
            if frame == 2:
                ids = ids[:, [2, 0, 3, 1]].copy()
                ids[:, 2] += 2**32
                selected[1::4] = False
                dt[2::4] = 0
                reset[-1] = True
                selected[-1] = True
                impulse[~selected | reset | (dt == 0), 0] = np.nan
            if frame == 3:
                rate[::2] = 1200
        args = (ids, labels, moving, targets, sources, impulse, valid, dt)
        options = dict(decay_rate=rate, single_limit=2.45, accumulated_limit=3.05, quiet_limit=0.23,
                       sleep_duration=0.51, reset=reset)
        saved = None if previous is None else tuple(field.copy() for field in previous)
        with patch.object(numpy_ref, 'run', side_effect=AssertionError('unexpected reference launch')):
            actual = device.run(*args, **options, history=previous, selected=selected, launch=launch)
        if previous is not None:
            for field, before, after in zip(previous, saved, actual.history, strict=True):
                np.testing.assert_array_equal(field, before)
                assert not np.shares_memory(field, after)
        expected = numpy_ref.run(*args[:7], np.where(selected, dt, 0), **options, history=reference)
        if not selected.all():
            for field, old in zip(expected.history, reference, strict=True):
                field[~selected] = old[~selected]
        _compare(actual, expected, ~selected | reset | (dt == 0))
        count, total = _thresholds(expected, reference, ids, labels, moving, dt, selected, options)
        near += count
        points += total
        if scenario == 'micro' and frame == 5:
            assert actual.accumulated[0, :2].all() and not actual.single.any()
        if scenario == 'merge' and frame == 2:
            assert actual.wake[0, 1] and not actual.wake[0, 0]
        if scenario == 'clocks' and frame == 2:
            assert not actual.history.asleep[:, :2].any() and actual.history.asleep[:, 2].all()
        previous, reference = actual.history, expected.history
        assert calls == (frame + 1) * ((size + 127) // 128)
    assert near <= 0.01 * points


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _step(dtype, history=None, events=(), *, ids=(10, 20, 30), islands=(2, 2, -1),
          dynamic=(True, True, True), dt=0.25, reset=False, rate=0):
    target, source, impulse, valid = np.array(events).reshape(-1, 4).T
    return memory.run(np.array([ids]), np.array([islands]), np.array([dynamic], bool),
                      target[None].astype(int), source[None].astype(int), impulse[None].astype(dtype),
                      valid[None].astype(bool), dt, decay_rate=rate, single_limit=4, accumulated_limit=5,
                      quiet_limit=0.5, sleep_duration=0.5, reset=reset, history=history)


def test_single_and_recovery(dtype):
    sleeping = _step(dtype, dt=0.5).history
    assert sleeping.asleep.all()
    hit = _step(dtype, sleeping, [(1, 9, -4, 1)])
    np.testing.assert_array_equal(hit.single, [[True, True, False]])
    np.testing.assert_array_equal(hit.wake, hit.single)
    np.testing.assert_array_equal(hit.active, hit.single)
    assert not hit.accumulated.any()
    np.testing.assert_array_equal(hit.history.activity, [[0, 4, 0]])
    np.testing.assert_array_equal(hit.history.quiet_time, [[0, 0, 0.5]])
    for frame, expected in enumerate((2, 1, 0.5, 0.25), 1):
        hit = _step(dtype, hit.history, rate=4 * math.log(2))
        assert not hit.wake.any()
        assert hit.history.activity[0, 1] == dtype(expected)
        assert hit.history.quiet_time[0, 0] == max(0, frame - 2) * 0.25
        assert hit.active[0, 1] == (frame < 4)


def test_repeated_micro_impulses(dtype):
    state = _step(dtype, dt=1).history
    for frame in range(1, 12):
        result = _step(dtype, state, [(frame % 2, 7, 0.5, 1)])
        assert not result.single.any()
        np.testing.assert_array_equal(result.wake, [[frame == 10, frame == 10, False]])
        np.testing.assert_array_equal(result.accumulated, [[frame >= 10, frame >= 10, False]])
        assert result.history.activity.sum() == frame * 0.5
        state = result.history


def test_sources_and_invalid_padding(dtype):
    events = [(99, 2, np.nan, 0), (0, 2, 1, 1), (0, 2, np.nan, 1), (0, 3, -2, 1), (1, 2, 2, 1)]
    result = _step(dtype, _step(dtype, dt=1).history, events)
    np.testing.assert_array_equal(result.load, [[3, 2, 0]])
    for mask in (result.wake, result.single, result.accumulated):
        np.testing.assert_array_equal(mask, [[True, True, False]])


def test_pause_reset_and_resume(dtype):
    old = _step(dtype, events=[(1, 4, 2, 1)], dt=0.75).history
    paused = _step(dtype, old, [(999, 0, np.nan, 1)], ids=(30, 10, 20), dt=0, rate=9)
    for actual, previous in zip(paused.history, old, strict=True):
        np.testing.assert_array_equal(actual, previous[:, [2, 0, 1]])
        assert not np.shares_memory(actual, previous)
    assert not any(field.any() for field in paused[1:])
    resumed = _step(dtype, paused.history, dt=0.5, rate=math.log(4))
    np.testing.assert_array_equal(resumed.history.activity, [[0, 1, 0]])
    for dt in (0, 0.5):
        cleared = _step(dtype, old, [(0, 1, 100, 1)], reset=True, dt=dt)
        assert not any(field.any() for field in (*cleared.history[1:], *cleared[1:]))


def test_history_pollution(dtype):
    old = _step(dtype, events=[(0, 1, 8, 1), (1, 2, 2, 1)], dt=1).history
    current = _step(dtype, old, ids=(20, 40, 30), islands=(-1, -1, -1))
    np.testing.assert_array_equal(current.history.activity, [[2, 0, 0]])
    np.testing.assert_array_equal(current.history.quiet_time, [[0, 0.25, 0.5]])
    np.testing.assert_array_equal(current.history.asleep, [[False, False, True]])
    restored = _step(dtype, current.history, islands=(-1, -1, -1))
    np.testing.assert_array_equal(restored.history.activity, [[0, 2, 0]])
    np.testing.assert_array_equal(old.activity, [[8, 2, 0]])


def test_split_and_mixed_merge(dtype):
    state = _step(dtype, events=[(0, 4, 2, 1)], dt=1).history
    split = _step(dtype, state, islands=(7, 8, 8))
    np.testing.assert_array_equal(split.wake, [[False, False, True]])
    assert split.active.all()
    assert not split.history.quiet_time.any()
    separated = _step(dtype, split.history, islands=(-1, -1, -1))
    np.testing.assert_array_equal(separated.history.quiet_time, [[0, 0.25, 0.25]])
    merged = _step(dtype, separated.history, islands=(5, 5, 5))
    assert not merged.history.quiet_time.any()


def test_fixed_and_reactivated(dtype):
    old = _step(dtype, events=[(1, 1, 9, 1)]).history
    result = _step(dtype, old, [(1, 1, np.nan, 1)], dynamic=(1, 0, 1))
    assert not result.history.activity.any()
    np.testing.assert_array_equal(result.active, [[True, False, False]])
    np.testing.assert_array_equal(result.history.quiet_time, [[0.25, 0, 0.5]])
    next_frame = _step(dtype, result.history)
    np.testing.assert_array_equal(next_frame.history.quiet_time, [[0.25, 0.25, 0.5]])


def test_interrupted_quiet(dtype):
    state = _step(dtype).history
    state = _step(dtype, state, [(1, 0, 1, 1)]).history
    assert not state.quiet_time[0, :2].any()
    state = _step(dtype, state, rate=10, dt=0.375).history
    np.testing.assert_array_equal(state.quiet_time, [[0.375, 0.375, 0.5]])
    assert _step(dtype, state, dt=0.125).history.asleep.all()


def test_reject_ambiguous_or_corrupt_input(dtype):
    with pytest.raises(ValueError, match='unique'):
        _step(dtype, ids=(1, 2, 1))
    with pytest.raises(ValueError, match='target'):
        _step(dtype, events=[(-1, 1, 2, 1)])
    with pytest.raises(ValueError, match='step'):
        _step(dtype, dt=-1)
    old = _step(dtype).history
    old.activity[0, 0] = np.nan
    with pytest.raises(ValueError, match='inherited'):
        _step(dtype, old)
    assert not _step(dtype, old, reset=True).history.activity.any()


def _scalar(previous, ids, labels, dynamic, events, dt, rate, reset, counts):
    zero = (0., 0., False)
    state = {key: previous.get(key, zero) if moving and not reset else zero
             for key, moving in zip(ids, dynamic, strict=True)}
    output = np.zeros((len(ids), 5))
    if reset or not dt:
        return state, output
    groups = {}
    for slot, key in enumerate(ids):
        if not dynamic[slot]:
            continue
        contributions = {}
        for target, source, value, valid in events:
            if valid and target == slot:
                contributions.setdefault(source, abs(float(value)))
        output[slot, 0] = math.fsum(contributions.values())
        activity, clock, asleep = state[key]
        state[key] = activity * math.exp(-rate * dt) + output[slot, 0], clock, asleep
        group = labels[slot] if labels[slot] >= 0 else ('body', key)
        groups.setdefault(group, []).append(slot)
    for slots in groups.values():
        activity, clocks, sleeping = zip(*(state[ids[slot]] for slot in slots), strict=True)
        load = math.fsum(output[slot, 0] for slot in slots)
        total = math.fsum(activity)
        clock = min(clocks) + dt
        for value, limit in ((load, 3.17), (total, 4.23), (total, 1.13), (clock, 0.73)):
            counts[0] += abs(value - limit) < 16 * np.finfo(np.float32).eps * (limit + 1)
            counts[1] += 1
        if load >= 3.17 or total >= 4.23 or len(set(sleeping)) > 1:
            asleep, clock = False, 0.
        elif all(sleeping):
            asleep, clock = True, 0.73
        elif total > 1.13:
            asleep, clock = False, 0.
        else:
            asleep, clock = clock >= 0.73, min(clock, 0.73)
        for slot in slots:
            key = ids[slot]
            output[slot, 1:] = load >= 3.17, total >= 4.23, state[key][2] and not asleep, not asleep
            state[key] = state[key][0], clock, asleep
    return state, output


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_trajectory(dtype, nenv):
    rng = np.random.default_rng(430 + nenv)
    history = None
    states = [{} for _ in range(nenv)]
    counts = [0, 0]
    worst = 0.
    for frame in range(24):
        shape = (nenv, 6)
        ids = rng.permuted(np.tile(np.arange(6) * 17 + 100, (nenv, 1)), axis=1)
        ids[:, 0] += 200 * (frame % 5 == 0)
        labels = rng.integers(-1, 3, shape)
        dynamic = rng.random(shape) > 0.13
        slots = (nenv, (0, 3, 10, 6)[frame % 4])
        target = rng.integers(0, 6, slots)
        source = rng.integers(0, 3, slots)
        impulse = rng.uniform(-2, 2, slots).astype(dtype)
        valid = rng.random(slots) > (0 if frame % 4 == 1 else 0.35)
        dt = rng.choice([0., 0.0625, 0.25, 0.5], nenv).astype(dtype)
        rate = rng.uniform(0, 4, nenv).astype(dtype)
        reset = rng.random(nenv) < 0.07
        result = memory.run(ids, labels, dynamic, target, source, impulse, valid, dt, decay_rate=rate,
                            single_limit=3.17, accumulated_limit=4.23, quiet_limit=1.13, sleep_duration=0.73,
                            history=history, reset=reset)
        history = result.history
        np.testing.assert_array_equal(history.body_id, ids)
        expected = np.empty((*shape, 8))
        for env in range(nenv):
            events = list(zip(target[env], source[env], impulse[env], valid[env], strict=True))
            states[env], expected[env, :, 3:] = _scalar(
                states[env], ids[env], labels[env], dynamic[env], events, float(dt[env]), float(rate[env]),
                reset[env], counts)
            expected[env, :, :3] = [states[env][key] for key in ids[env]]
        for index, actual in enumerate((*history[1:], *result[1:])):
            reference = expected[..., index]
            if index in (0, 1, 3):
                assert actual.dtype == dtype
                ratio = abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (abs(reference) + 1))
                assert np.all(ratio <= 1)
                worst = max(worst, ratio.max())
                np.testing.assert_array_equal(actual[reference == 0], 0)
            else:
                assert actual.dtype == bool
                np.testing.assert_array_equal(actual, reference)
    assert counts[0] <= 0.01 * counts[1]
