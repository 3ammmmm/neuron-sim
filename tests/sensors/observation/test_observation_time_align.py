"""Float32 paired checks for runtime sampling, including exact source identity."""

import math
from bisect import bisect_left, bisect_right
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sensors.observation.observation_history.reference import observation_history
from neuron_sim.sensors.observation.observation_time_align.reference import observation_time_align
from neuron_sim.sensors.observation.observation_time_align.reference import observation_time_align as reference
from tests.support.chip_probe import resources

CASES = ('wrap', 'ties', 'partial', 'reset', 'empty', 'holes', 'bad-time', 'bad-value',
         'shared', 'shift', 'antipodal', 'small-angle', 'singleton', 'stale', 'shuffled', 'tail')


def frame(case):
    nenv = 129 if case in ('tail', 'shuffled') else (1 if case in ('ties', 'singleton', 'wrap') else 7)
    capacity = 1 if case == 'singleton' else 5
    kinds = ('continuous', 'rotation', 'discrete', 'continuous')
    rng = np.random.default_rng(152)
    ring = rng.uniform(-2, 2, (nenv, capacity, 7)).astype('f')
    ring[:, :, 1:5] /= np.linalg.norm(ring[:, :, 1:5], axis=-1, keepdims=True)
    ring[:, :, 5] = np.arange(nenv * capacity).reshape(nenv, capacity)
    cursor = (np.arange(nenv) + 2) % capacity
    length = np.full(nenv, capacity, np.uint32)
    time = np.tile(np.array([8, 11, 1, 3, 6], 'f')[:capacity], (nenv, 1))
    stamps = time[:, :, None] + np.array([0, 0.5, -0.25, 1], 'f')
    current = 2**48 + np.arange(nenv) + 3
    episode = np.broadcast_to(current[:, None], time.shape).copy()
    query = np.tile(np.array([-1, 1, 3, 4.25, 6.5, 8, 8.5, 10, 12], 'f'), (nenv, 1))
    present = np.ones(stamps.shape, bool)
    limit = np.array([2, 3, 1, 0], 'f')
    if case == 'ties':
        stamps[:, [0, 2, 4]] = 8
        ring[:, 0, 1:5] = [-1, -0., 0, 0]
    elif case == 'partial':
        length[:] = np.arange(nenv) % (capacity + 1)
    elif case == 'reset':
        episode[:, 0] -= 2**48
        episode[:, 1] -= 1
        episode[:, 2] += 2**32
        episode[0] -= 2**16
    elif case == 'empty':
        present[:, :, 1] = False
        present[0] = False
    elif case == 'holes':
        present = rng.random(stamps.shape) < 0.55
    elif case == 'bad-time':
        stamps[:, :3, :] = np.array([np.nan, np.inf, -np.inf])[:, None]
    elif case == 'bad-value':
        ring[:, 0, 0] = np.nan
        ring[:, 3, 1:5] = 0
        ring[:, 1, 4] = np.inf
        ring[:, 2, 5] = -np.inf
        ring[:, 4, 6] = np.nan
    elif case == 'shared':
        stamps, present, limit = time, None, np.inf
    elif case == 'shift':
        query += np.arange(nenv)[:, None] / 4 + 0.125
    elif case in ('antipodal', 'small-angle'):
        ring[:, :, 1:5] = [1, 0, 0, 0]
        ring[:, ::2, 1:5] = [-1, 0, 0, 0] if case == 'antipodal' else [1, 0.0001, 0, 0]
    elif case == 'stale':
        limit = 0.
    elif case in ('shuffled', 'tail'):
        query += rng.uniform(-1, 1, query.shape).astype('f')
        length[:-1] = rng.integers(0, capacity + 1, nenv - 1)
        if case == 'shuffled':
            order = rng.permutation(nenv)
            ring, cursor, length, stamps, episode, current, query, present = (
                field[order] for field in (ring, cursor, length, stamps, episode, current, query, present))
    args = ring, cursor, length, stamps, episode, current, query, kinds
    for array in (*args[:-1], present, limit):
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    return args, dict(present=present, max_age=limit)


def check(actual, expected, kinds):
    for name in ('left', 'right', 'missing', 'valid'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True, err_msg=name)
    fixed = np.repeat(expected.missing | (expected.left == expected.right) | (np.asarray(kinds) == 'discrete'),
                      [4 if kind == 'rotation' else 1 for kind in kinds], axis=2)
    np.testing.assert_array_equal(actual.observation[fixed].view('u4'), expected.observation[fixed].view('u4'))
    for name in ('age', 'observation'):
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        finite = np.isfinite(want)
        np.testing.assert_array_equal(got[~finite], want[~finite])
        target = want[finite].astype('d')
        ratio = abs(got[finite] - target) / (16 * np.finfo('f').eps * (abs(target) + 1))
        assert ratio.max(initial=0) <= 1


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_sampling(case):
    from neuron_sim.sensors.observation.observation_time_align import kernel as align
    from tests.support.kernel_contract_checks import simulator_only
    args, kwargs = frame(case)
    expected = reference(*args, **kwargs)
    with simulator_only():
        actual = align.observation_time_align(*args, **kwargs)
    check(actual, expected, args[-1])
    if case == 'ties':
        np.testing.assert_array_equal(actual.left[0, 5], 0)
        np.testing.assert_array_equal(actual.right[0, 5], 0)


@pytest.mark.simulator
def test_reuse_with_changed_query_and_cursor():
    from neuron_sim.runtime import launcher
    from neuron_sim.sensors.observation.observation_time_align import kernel as align
    from tests.support.kernel_contract_checks import simulator_only
    args, kwargs = frame('ties')
    model, data = align.prepare(*args, **kwargs)
    for cursor, shift in ((2, 0), (4, 0), (4, 1.75)):
        changed = data.replace(cursor=np.array([cursor]), query=data.query + shift)
        with simulator_only():
            actual = launcher.run_segment(model, changed, align.BINDING.segment, device='sim')
        assert launcher.last_run()['executed'] == 'simulator'
        inputs = (args[0], changed.cursor, *args[2:6], changed.query, args[-1])
        check(actual, reference(*inputs, **kwargs), args[-1])
    assert len(model._kernels) == 1


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled(case, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.observation_time_align import kernel as align
    from tests.support import compiled

    compile_neff = compiled._compile_bir_to_neff

    def with_stats(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)

    monkeypatch.setattr(compiled, '_compile_bir_to_neff', with_stats)
    args, kwargs = frame(case)
    expected = reference(*args, **kwargs)
    model, data = align.prepare(*args, **kwargs)
    kernel = align.build(model)
    batches = 0
    for batch, inputs in enumerate(kernel.batches(data)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        path, outputs = compiled.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(path).stat().st_size > 0
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
        rows = batch * 128 + np.arange(128)
        rows[rows >= data.nenv] = 0
        target = align.TimeAlignResult(*(field[rows] for field in expected))
        actual = []
        for output, field in zip(outputs, target, strict=True):
            assert output.shape == (128, 1, *field.shape[1:])
            assert output.dtype == (np.float32 if field.dtype == np.float32 else np.int32)
            if field.dtype == bool:
                assert ((output == 0) | (output == 1)).all()
            actual.append(output[:, 0].astype(field.dtype, copy=False))
        check(align.TimeAlignResult(*actual), target, model.kinds)
        batches += 1
    assert batches == (data.nenv + 127) // 128


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected):
    error = np.abs(actual.astype(np.float64) - expected)
    ratio = error / (16 * np.finfo(actual.dtype).eps * (np.abs(expected) + 1))
    assert np.max(ratio, initial=0) <= 1


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('capacity', [1, 5, 9])
def test_event_lists(dtype, nenv, capacity):
    kinds = ('continuous', 'rotation', 'discrete', 'continuous')
    blocks = (slice(0, 1), slice(1, 5), slice(5, 6), slice(6, 7))
    ring = np.full((nenv, capacity, 7), np.nan, dtype=dtype)
    times = np.full((nenv, capacity, 4), np.nan, dtype=dtype)
    present = np.zeros(times.shape, dtype=bool)
    episode = np.zeros(ring.shape[:2], dtype=int)
    current = np.full(nenv, 2)
    cursor = np.zeros(nenv, dtype=np.uint32)
    length = np.zeros(nenv, dtype=int)
    query = np.empty((nenv, 8), dtype=dtype)
    limit = np.array([2, 4, 1, 3], dtype=dtype)
    expected = np.zeros((*query.shape, 7))
    left = np.full((*query.shape, 4), -1, dtype=np.intp)
    right = np.full_like(left, -1)
    age = np.full(left.shape, np.inf)
    missing = np.ones(left.shape, dtype=bool)
    exact = np.ones(expected.shape, dtype=bool)
    for env in range(nenv):
        events = []
        count = 3 * capacity + 2 + env % 5 if env % 6 != 1 else env % capacity
        clock = 0
        for step in range(count):
            slot = int(cursor[env])
            clock += (1, 3, 2, 5)[step % 4]
            stamp = np.array([clock, clock + 0.5, clock - 0.25, clock + 1], dtype=dtype)
            mask = [(step + env + channel) % (channel + 3) != 0 for channel in range(4)]
            angle = 0.04 * step
            sign = (-1) ** step
            frame = np.array([env + step**2, sign * math.cos(angle), 0, sign * math.sin(angle), 0,
                              step % 5, -env - step / 3], dtype=dtype)
            generation = 1 if env % 3 == 2 and step < count - 2 else 2
            events.append((slot, generation, stamp, mask, frame))
            ring[env, slot], times[env, slot], present[env, slot] = frame, stamp, mask
            episode[env, slot] = generation
            cursor[env] = 0 if slot + 1 == capacity else slot + 1
        length[env] = min(count, capacity)
        query[env] = clock + np.array([1, -3.25, 0, -8, -0.75, 2, -40, -3.25])
        for channel, block in enumerate(blocks):
            samples = [(float(stamp[channel]), slot, frame[block].astype(float))
                       for slot, generation, stamp, mask, frame in events[-capacity:]
                       if generation == 2 and mask[channel]]
            stamps = [sample[0] for sample in samples]
            for index, target in enumerate(query[env].tolist()):
                low, high = bisect_right(stamps, target) - 1, bisect_left(stamps, target)
                key = env, index, channel
                if high < len(samples):
                    right[key] = samples[high][1]
                if low < 0:
                    continue
                time, left[key], start = samples[low]
                age[key] = target - time
                if channel != 2 and high == len(samples):
                    continue
                missing[key] = False
                if channel == 2 or low == high:
                    expected[env, index, block] = start
                    continue
                exact[env, index, block] = False
                last, _, end = samples[high]
                weight = (target - time) / (last - time)
                if channel == 1:
                    initial = math.atan(start[2] / start[0])
                    angle = initial + weight * (math.atan(end[2] / end[0]) - initial)
                    expected[env, index, block] = np.sign(start[0]) * np.array([math.cos(angle), 0, math.sin(angle), 0])
                else:
                    expected[env, index, block] = start + weight * (end - start)

    for array in (ring, cursor, length, times, episode, current, query, present, limit):
        array.flags.writeable = False
    result = observation_time_align(ring, cursor, length, times, episode, current, query, kinds,
                                    present=present, max_age=limit)
    assert result.observation.dtype == dtype
    assert_array_equal(result.observation[exact], expected[exact])
    _check(result.observation, expected)
    assert_array_equal(result.left, left, strict=True)
    assert_array_equal(result.right, right, strict=True)
    assert_array_equal(result.age, age.astype(dtype), strict=True)
    assert_array_equal(result.missing, missing, strict=True)
    assert_array_equal(result.valid, ~missing & (age <= limit), strict=True)


def test_episode_restart_with_overlapping_times(dtype):
    ring = np.array([[[90, 9], [100, 10], [30, 3], [70, 7]]], dtype=dtype)
    times = np.array([[4, 6, 3, 7]], dtype=dtype)
    episode = np.array([[1, 1, 2, 2]])
    query = np.array([[4, 6, 8, 2]], dtype=dtype)
    args = ring, np.array([0]), np.array([4]), times, episode
    result = observation_time_align(*args, np.array([2]), query, ('continuous', 'discrete'), max_age=1)
    assert_array_equal(result.observation, [[[40, 3], [60, 3], [0, 7], [0, 0]]])
    assert_array_equal(result.left, [[[2, 2], [2, 2], [3, 3], [-1, -1]]])
    assert_array_equal(result.right, [[[3, 3], [3, 3], [-1, -1], [2, 2]]])
    assert_array_equal(result.missing, [[[False, False], [False, False], [True, False], [True, True]]])
    assert_array_equal(result.valid, [[[True, True], [False, False], [False, True], [False, False]]])
    reset = observation_time_align(*args, np.array([3]), query, ('continuous', 'discrete'))
    assert reset.missing.all() and not reset.valid.any()
    assert_array_equal(reset.observation, 0)
    assert_array_equal(reset.age, np.inf)
    assert_array_equal(reset.left, -1)
    assert_array_equal(reset.right, -1)


@pytest.mark.parametrize('angle', [0, 1e-5, math.pi / 3, math.pi / 2])
def test_signed_rotation(dtype, angle):
    axis = np.array([2, -2, 1]) / 3
    end = -np.r_[math.cos(angle), axis * math.sin(angle)]
    ring = np.array([[[1, 0, 0, 0], end]], dtype=dtype)
    result = observation_time_align(ring, np.array([0]), np.array([2]), np.array([[1, 9]], dtype=dtype),
                                    np.zeros((1, 2), int), np.zeros(1, int), np.array([[1, 3, 9]], dtype=dtype),
                                    ('rotation',))
    assert_array_equal(result.observation[:, [0, 2]], ring)
    rounded = -ring[0, 1].astype(float)
    magnitude = np.linalg.norm(rounded[1:])
    quarter = math.atan2(magnitude, rounded[0]) / 4
    direction = rounded[1:] / magnitude if magnitude else axis
    _check(result.observation[0, 1], np.r_[math.cos(quarter), direction * math.sin(quarter)])
    assert result.valid.all()


def test_newest_tie_and_invalid_samples(dtype):
    ring = np.array([[[6], [12], [999], [1], [np.nan], [3], [7]]], dtype=dtype)
    times = np.array([[2, 8, 4, 0, 4, 2, np.inf]], dtype=dtype)
    result = observation_time_align(ring, np.array([2]), np.array([6]), times, np.ones((1, 7), int),
                                    np.ones(1, int), np.array([[2, 4, 1]], dtype=dtype), ('continuous',))
    assert_array_equal(result.left[..., 0], [[0, 0, 3]])
    assert_array_equal(result.right[..., 0], [[0, 1, 0]])
    assert_array_equal(result.observation[..., 0], [[6, 8, 3.5]])
    assert_array_equal(result.age[..., 0], [[0, 2, 1]])


def test_history_wrap_and_paused_reset(dtype):
    ring = np.zeros((2, 3, 6), dtype=dtype)
    cursor = np.zeros(2, dtype=int)
    length = np.zeros_like(cursor)
    for step in range(5):
        frame = np.array([[step, step * 2, 1, 0, 0, 0], [step, 99, 0, 1, 0, 0]], dtype=dtype)
        if step == 3:
            frame[0, 2:] = 0
        history = observation_history(frame, ring, cursor, length, [], active=[True, step < 4],
                                      reset_ids=[1] if step == 4 else [])
        ring, cursor, length = history.ring, history.cursor, history.length
    result = observation_time_align(ring[..., 1:], cursor, length, ring[..., 0], np.zeros((2, 3), int),
                                    np.zeros(2, int), np.array([[3], [0]], dtype=dtype), ('continuous', 'rotation'))
    assert_array_equal(result.left, [[[0, 2]], [[-1, -1]]])
    assert_array_equal(result.right, [[[0, 1]], [[-1, -1]]])
    assert_array_equal(result.observation, [[[6, 1, 0, 0, 0]], [[0, 0, 0, 0, 0]]])
    assert_array_equal(result.valid, [[[True, True]], [[False, False]]])


@pytest.mark.parametrize('bad', ['cursor', 'length', 'query', 'kinds', 'present', 'max_age', 'episode', 'timestamps'])
def test_invalid_history(bad):
    arguments = dict(ring=np.ones((1, 2, 1)), cursor=np.array([0]), length=np.array([2]), timestamps=np.ones((1, 2)),
                     episode=np.zeros((1, 2), int), current_episode=np.zeros(1, int), query=np.ones((1, 1)),
                     kinds=('continuous',))
    invalid = dict(cursor=np.array([2]), length=np.array([-1]), query=np.array([[np.nan]]), kinds=('rotation',),
                   present=np.ones((1, 2, 1)), max_age=-1, episode=np.zeros((1, 2)), timestamps=np.ones((1, 1)))
    arguments[bad] = invalid[bad]
    with pytest.raises(ValueError):
        observation_time_align(**arguments)
