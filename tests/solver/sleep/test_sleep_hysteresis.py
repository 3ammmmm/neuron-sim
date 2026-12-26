"""Replay both physical implementations independently of the float32 state stream.

Then independent chronological replay and hand-computed island transitions.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.solver.sleep.sleep_hysteresis import reference as numpy_ref
from neuron_sim.runtime.flags import bit
from neuron_sim.solver.sleep.sleep_hysteresis import reference as sleep
from tests.support import compiled

BOUND = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('compiler', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.sleep.sleep_hysteresis import kernel

    calls = []
    simulate = _conv.Kernel.simulate_batch
    if request.param == 'compiler':
        compile_trn2 = compiled.namespace()['compile_trn2']

    def execute(program, *inputs):
        assert 0 < program.sbuf_peak <= _conv.CAPACITY
        folder = tmp_path / str(len(calls))
        calls.append(program.segment)
        if request.param == 'nki':
            return simulate(program, *inputs)
        folder.mkdir()
        neff, outputs = compile_trn2(program.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size and (folder / 'sg00/instruction_stats.txt').stat().st_size
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', execute)

    def advance(state, *args, G=1, **kwargs):
        before = len(calls)
        result = kernel.run(state, *args, G=G, **kwargs)
        assert calls[before:] == ['sleep_hysteresis'] * ((len(state.head) + 128 * G - 1) // (128 * G))
        return result

    return advance


def _compare(actual, expected):
    for name in expected.state._fields:
        np.testing.assert_array_equal(getattr(actual.state, name), getattr(expected.state, name),
                                      strict=True, err_msg=name)
    for name in ('flags', 'wake'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True, err_msg=name)
    assert actual.mean.dtype == np.float32 and actual.mean.shape == expected.mean.shape
    baseline = expected.mean.astype(np.float64)
    error = np.abs(actual.mean - baseline) / (np.abs(baseline) + 1)
    assert np.all(error <= BOUND), error.max()
    return error.max() / BOUND


def _replay(launch, nenv, capacity, frames, G=1):
    previous = reference = None
    worst = 0.
    near = decisions = 0
    rows = np.arange(nenv)
    for labels, values, step, options in frames:
        shape = (nenv, np.shape(labels)[-1])
        if previous is None:
            previous = numpy_ref.init_state(*shape, capacity, np.float32)
            reference = numpy_ref.init_state(*shape, capacity, np.float32)
        labels = np.broadcast_to(np.asarray(labels, np.int32), shape)
        activity = np.broadcast_to(np.asarray(values, np.float32), shape)
        wake = options.get('wake', np.zeros(shape, bool))
        limits = options.get('limits', (1., 3., .46, .34))
        args = labels, activity, step, *limits, wake
        flags = (rows.astype(np.int32) << 2) | 0x41000002
        kwargs = dict(reset=options.get('reset'), flags=flags)
        for field in (*previous, flags, wake):
            field.setflags(write=False)
        expected = numpy_ref.run(reference, *args, **kwargs)
        actual = launch(previous, *args, G=G, **kwargs)
        worst = max(worst, _compare(actual, expected))
        low, high, entry, departure = (np.broadcast_to(np.asarray(value, np.float32), (nenv,))[:, None]
                                       for value in limits)
        sampled = expected.state.count > 0
        threshold = np.where(reference.asleep, high, low)
        dwell = np.where(reference.asleep, departure, entry)
        eligible = sampled & np.where(reference.asleep, expected.mean >= high, expected.mean <= low)
        elapsed = np.where(expected.state.count == 1, 0., reference.elapsed) if capacity > 1 else reference.elapsed
        timer = elapsed + np.broadcast_to(np.asarray(step, np.float32), (nenv,))[:, None]
        for value, limit, mask in ((expected.mean, threshold, sampled), (timer, dwell, eligible)):
            near += np.count_nonzero(mask & (abs(value - limit) < BOUND * (abs(limit) + 1)))
            decisions += np.count_nonzero(mask)
        previous, reference = actual.state, expected.state
    assert near * 100 <= decisions
    return actual


@pytest.mark.parametrize(('nenv', 'capacity', 'G'), [(1, 1, 1), (7, 3, 1), (129, 4, 1), (129, 5, 2)])
def test_wrap_and_reset(launch, nenv, capacity, G):
    rows = np.arange(nenv)
    frames = []
    for turn in range(capacity + 3):
        step = .113 + .037 * ((turn + rows) % 5)
        values = np.stack(np.broadcast_arrays(.07 * turn + rows * .001, .17 + .03 * turn,
                                              4.2 + rows * .013 + turn, .03 * turn), -1)
        reset = (rows % 5 == 2) & (turn == 2)
        frames.append(([2**25, 2**25, 2**25 + 1, -1], values, step, dict(reset=reset)))
    result = _replay(launch, nenv, capacity, frames, G)
    assert result.state.head[0, 0] == 3 % capacity
    assert result.state.count[0, 0] == capacity


def test_dwell_and_spike(launch):
    frames = [([4, 4], [0., peak], step, {}) for peak, step in
              [(.4, .25), (1.8, .18), (.2, .25), (.6, .25), (9., .15), (2., .18), (5., .2), (4., .2)]]
    result = _replay(launch, 1, 1, frames)
    assert result.wake.all() and not result.state.asleep.any()


def test_split_rename_and_unanimous_merge(launch):
    frames = [(labels, [.1, .4, .2, .7], .26, {}) for labels in
              ([7, 7, 7, 7], [9, 9, 9, 9], [-1, -1, 1, 1], [0, 0, -1, -1])]
    result = _replay(launch, 7, 4, frames)
    assert result.state.asleep.all()
    np.testing.assert_array_equal(result.state.count[0], [1, 1, 4, 4])


def test_mixed_and_external_wake(launch):
    wake = np.zeros((7, 4), bool)
    wake[::2, 3] = True
    frames = [([0, 1, 2, 2], [.4, 5., .25, .1], .28, {})] * 2
    frames.append(([5, 5, 6, 6], [.1] * 4, .13, dict(wake=wake, limits=(1., 3., 0., 0.))))
    result = _replay(launch, 7, 3, frames)
    assert result.wake[:, :2].all() and result.wake[::2, 2:].all()
    assert result.state.asleep[1::2, 2:].all()


def test_fault_isolation(launch):
    step = np.array([.2, .2, .2, 0., np.inf, .2, .2])
    high = np.array([3., 3., 3., 3., 3., .5, np.nan])
    values = np.full((7, 4), .4, np.float32)
    values[:3, 1] = [np.nan, np.inf, -1.]
    labels = np.tile([1, 1, 2, -1], (7, 1))
    labels[2, 3] = -2
    frames = [([1, 1, 2, -1], [.1] * 4, .5, {}),
              (labels, values, step, dict(limits=(1., high, .46, .34)))]
    result = _replay(launch, 7, 2, frames)
    assert result.wake[3:].all() and not result.wake[:3, 2].any()
    assert (result.flags & 1).all()


def test_inclusive_thresholds(launch):
    values = np.full((129, 2), .25, np.float32)
    values[0, 0] = 1.
    spike = np.full_like(values, 4.5)
    spike[-1, 1] = 3.
    frames = [([-1, -1], activity, .5, {}) for activity in (values, spike)]
    result = _replay(launch, 129, 1, frames, G=2)
    assert result.wake.all() and not result.state.asleep.any()


def test_environment_limits(launch):
    rows = np.arange(7)
    limits = (.43 + .1 * rows, 3.13 + .2 * rows, .21 + .1 * rows, .23 + .04 * rows)
    frames = [([-1, -1], [value, .12], .25, dict(limits=limits)) for value in (.61, .62, .65, 8.1, 5.1)]
    result = _replay(launch, 7, 2, frames)
    assert result.state.asleep[:, 1].all() and not result.state.asleep[:, 0].all()


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def advance(state, values, labels=None, step=0.25, wake=None, **kwargs):
    activity = np.asarray([values], dtype=state.samples.dtype)
    if labels is None:
        labels = [0] * len(values)
    if wake is None:
        wake = [False] * len(values)
    return sleep.run(state, np.array([labels]), activity, step, 1, 3, 0.5, 0.5, np.array([wake]), **kwargs)


def test_threshold_round_trip(dtype):
    state = sleep.init_state(1, 2, 1, dtype)
    for peak, asleep, elapsed, wake in [
        (0, False, 0.25, False), (2, False, 0, False), (1, False, 0.25, False),
        (1, True, 0, False), (4, True, 0.25, False), (2, True, 0, False),
        (3, True, 0.25, False), (3, False, 0, True), (2, False, 0, False),
    ]:
        result = advance(state, [0, peak])
        state = result.state
        np.testing.assert_array_equal(state.asleep, asleep)
        np.testing.assert_array_equal(state.elapsed, elapsed)
        np.testing.assert_array_equal(result.wake, wake)
        np.testing.assert_array_equal(result.mean, peak)


def test_distinct_dwell_times(dtype):
    state = sleep.init_state(1, 1, 1, dtype)
    for value, step, asleep, elapsed in [
        (0, 0.375, False, 0.375), (0, 0.25, True, 0),
        (5, 0.125, True, 0.125), (5, 0.25, False, 0),
    ]:
        result = sleep.run(state, np.array([[0]]), np.array([[value]], dtype), step,
                           1, 3, 0.5625, 0.3125, np.array([[False]]))
        state = result.state
        assert state.asleep.item() == asleep
        assert state.elapsed.item() == elapsed


def test_short_spike_and_wrap(dtype):
    state = sleep.init_state(1, 1, 3, dtype)
    for index, (value, step, mean) in enumerate([
        (0, 0.5, 0), (8, 0.125, 1.6), (0, 0.375, 1), (0, 0.5, 1),
        (0, 0.125, 0), (4, 0.375, 1.5), (4, 0.5, 3.5),
    ]):
        result = advance(state, [value], step=step)
        state = result.state
        np.testing.assert_array_equal(result.mean, dtype(mean))
        assert state.head.item() == (index + 1) % 3
        assert state.count.item() == min(index + 1, 3)
        assert state.asleep.item() == (index < 6)


def test_renumber_split_and_reuse(dtype):
    state = sleep.init_state(1, 4, 4, dtype)
    state = advance(state, [0, 8, 0, 0], [2, 2, 5, 5]).state
    result = advance(state, [0, 4, 0, 0], [5, 7, 2, 2])
    np.testing.assert_array_equal(result.mean, [[4, 6, 0, 0]])
    np.testing.assert_array_equal(result.state.asleep, [[False, False, True, True]])
    result = advance(result.state, [0, 0, 0, 0], [2, 2, 5, 5])
    np.testing.assert_array_equal(result.state.count, [[1, 1, 3, 3]])
    np.testing.assert_array_equal(result.state.elapsed, [[0.25, 0.25, 0, 0]])
    np.testing.assert_array_equal(result.state.samples, 0)
    np.testing.assert_array_equal(result.state.asleep, [[False, False, True, True]])


def test_recombine_sleepers_then_mixed(dtype):
    state = sleep.init_state(1, 3, 4, dtype)
    state = advance(state, [0, 1, 6], [-1, -1, -1], step=0.5).state
    result = advance(state, [4, 1, 6], [1, 1, -1])
    np.testing.assert_array_equal(result.mean, [[4, 4, 6]])
    np.testing.assert_array_equal(result.state.asleep, [[True, True, False]])
    np.testing.assert_array_equal(result.state.elapsed, [[0.25, 0.25, 0]])
    result = advance(result.state, [0, 0, 0], [1, -1, 1], step=0.5)
    np.testing.assert_array_equal(result.wake, [[True, False, True]])
    np.testing.assert_array_equal(result.state.count, [[0, 2, 0]])
    np.testing.assert_array_equal(result.state.asleep, [[False, True, False]])


def test_wake_overrides_zero_dwell(dtype):
    state = sleep.init_state(1, 3, 2, dtype)
    labels = np.array([[8, 8, -1]])
    activity = np.zeros((1, 3), dtype)
    for signal in (False, True, False):
        result = sleep.run(state, labels, activity, 1, 0, 1, 0, 0, np.array([[signal, False, False]]))
        state = result.state
        np.testing.assert_array_equal(state.asleep, [[not signal, not signal, True]])
        np.testing.assert_array_equal(result.wake, [[signal, signal, False]])
        if signal:
            np.testing.assert_array_equal(state.durations[0, :2], 0)
            np.testing.assert_array_equal(state.head, [[0, 0, 0]])


def test_reset_and_bad_state_isolation(dtype):
    state = sleep.init_state(4, 3, 3, dtype)
    labels = np.tile([0, 0, 1], (4, 1))
    activity = np.zeros(labels.shape, dtype)
    wake = np.zeros(labels.shape, bool)
    state = sleep.run(state, labels, activity, 1, 1, 2, 1, 1, wake).state
    before = tuple(field.copy() for field in state)
    flags = np.array([8, 4, 2, 16], np.uint32)
    activity[1, 1] = np.nan
    result = sleep.run(state, labels, activity, [1, 1, 0, 1], 1, 2, 1, 1, wake,
                       reset=np.array([True, False, False, False]), flags=flags)
    np.testing.assert_array_equal(result.state.count, [[0, 0, 0], [0, 0, 2], [0, 0, 0], [2, 2, 2]])
    np.testing.assert_array_equal(result.state.asleep, result.state.count > 0)
    fault = 1 << bit('BAD_STATE')
    np.testing.assert_array_equal(result.flags, [8, 4 | fault, 2 | fault, 16])
    np.testing.assert_array_equal(flags, [8, 4, 2, 16])
    for original, field in zip(before, state, strict=True):
        np.testing.assert_array_equal(field, original, strict=True)


def replay(previous, labels, values, step, limits, forced, reset, capacity):
    groups = {}
    for body, label in enumerate(labels):
        groups.setdefault(label if label >= 0 else ('single', body), set()).add(body)
    current = {}
    near = 0
    low, high, entry, departure = limits
    zero = step.dtype.type(0)
    for group in groups.values():
        parents = [record for members, record in previous.items() if members & group]
        bits = {record[2] for record in parents}
        asleep = bits == {True}
        history, elapsed = (parents[0][0].copy(), parents[0][1]) if len(parents) == 1 else ([], zero)
        wake = reset or len(bits) > 1 or any(forced[body] for body in group)
        if wake:
            history, elapsed, asleep, mean = [], zero, False, zero
        else:
            history.append((max(values[body] for body in group), step))
            window = history[-capacity:]
            mean = sum((peak * length for peak, length in window), zero) / sum((row[1] for row in window), zero)
            threshold, duration = (high, departure) if asleep else (low, entry)
            eligible = mean >= high if asleep else mean <= low
            elapsed = elapsed + step if eligible else zero
            if abs(mean - threshold) < 16 * np.finfo(np.float32).eps * (threshold + 1) or (
                eligible and abs(elapsed - duration) < 16 * np.finfo(np.float32).eps * (duration + 1)
            ):
                near += len(group)
            if eligible and elapsed >= duration:
                wake, asleep, elapsed = asleep, not asleep, zero
        current[frozenset(group)] = history, elapsed, asleep, mean, wake
    return current, near


@pytest.mark.parametrize('nenv,capacity', [(1, 1), (7, 2), (7, 5), (129, 7)])
def test_list_replay(dtype, nenv, capacity):
    rng = np.random.default_rng(3425 + nenv + capacity)
    nbody, frames = 6, 36
    shape = nenv, nbody
    state = sleep.init_state(*shape, capacity, dtype)
    previous = [{} for _ in range(nenv)]
    limits = rng.uniform([0.6, 2.1, 0.15, 0.09], [1.1, 3, 0.4, 0.25], (nenv, 4)).astype(dtype)
    near = 0
    for frame in range(frames):
        if frame % 9 == 0:
            labels = rng.integers(-1, 3, size=shape)
        step = rng.uniform(0.02, 0.19, nenv).astype(dtype)
        values = rng.uniform(0, 0.3 if frame % 15 < 8 else 6, shape).astype(dtype)
        wake = rng.random(shape) < 0.012
        reset = rng.random(nenv) < 0.02
        result = sleep.run(state, labels, values, step, *limits.T, wake, reset=reset)
        state = result.state
        expected = np.zeros((*shape, capacity, 2), dtype)
        head = np.zeros(shape, np.int32)
        count = np.zeros(shape, np.int32)
        elapsed = np.zeros(shape, dtype)
        mean = np.zeros(shape, dtype)
        asleep = np.zeros(shape, bool)
        propagated = np.zeros(shape, bool)
        for env in range(nenv):
            previous[env], boundary = replay(previous[env], labels[env], values[env], step[env], limits[env],
                                             wake[env], reset[env], capacity)
            near += boundary
            for group, (history, timer, sleeping, average, signal) in previous[env].items():
                for body in group:
                    for index, pair in enumerate(history):
                        expected[env, body, index % capacity] = pair
                    head[env, body] = len(history) % capacity
                    count[env, body] = min(capacity, len(history))
                    elapsed[env, body], mean[env, body] = timer, average
                    asleep[env, body], propagated[env, body] = sleeping, signal
        for actual, reference in zip((*state, result.mean, result.wake, result.flags),
                                     (labels, expected[..., 0], expected[..., 1], head, count, elapsed,
                                      asleep, mean, propagated, np.zeros(nenv, np.int32)), strict=True):
            np.testing.assert_array_equal(actual, reference, strict=True)
    if dtype == np.float32:
        assert near <= 0.01 * frames * nenv * nbody


@pytest.mark.parametrize('step,low,high', [(0, 1, 2), (np.inf, 1, 2), (1, 2, 2), (1, -1, 2), (1, 1, np.nan)])
def test_invalid_parameters(dtype, step, low, high):
    state = sleep.init_state(1, 1, 2, dtype)
    result = sleep.run(state, np.array([[0]]), np.zeros((1, 1), dtype), step, low, high, 0, 0, np.array([[False]]))
    assert result.flags.item() == 1 << bit('BAD_STATE')
    assert not result.state.asleep.item()
    assert not result.state.count.item()
