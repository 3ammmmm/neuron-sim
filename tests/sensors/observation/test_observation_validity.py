"""Scalar timeline checks for independently stamped channel blocks.

Exercise identical runtime frames in NKI and in the trn2 compiler simulator.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sensors.observation.observation_validity.reference import observation_validity
from neuron_sim.sensors.observation.observation_validity.reference import SampleHistory
from neuron_sim.sensors.observation.observation_validity.reference import observation_validity as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scalar_frame(step, records, clocks, sample, timestamp, valid, time, widths, limits, modes, default, resets, ends):
    observation = np.zeros_like(sample)
    age = np.full_like(timestamp, np.inf)
    source = np.zeros(valid.shape, np.uint8)
    usable = np.zeros_like(valid)
    stored = np.zeros_like(sample)
    stamps = np.zeros_like(timestamp)
    seen = np.zeros_like(valid)
    for env, now in enumerate(time):
        if env in resets or now < clocks[env]:
            records[env].clear()
        clocks[env] = now
        offset = 0
        for channel, width in enumerate(widths):
            block = slice(offset, offset + width)
            offset += width
            arrivals = records[env].setdefault(channel, [])
            stamp = timestamp[env, channel]
            components = tuple(sample[env, block])
            if valid[env, channel] and np.isfinite(stamp) and stamp <= now and all(map(np.isfinite, components)):
                arrivals.append((stamp, step, components))
            reason = 16
            if arrivals:
                latest, frame, values = max(arrivals)
                if not ends[env]:
                    stored[env, block] = values
                    stamps[env, channel] = latest
                    seen[env, channel] = True
                age[env, channel] = now - latest
                reason = 32 if now - latest > limits[channel] else 0
                new = frame == step
                if not reason and (new or modes[channel] == 'hold'):
                    observation[env, block] = values
                    usable[env, channel] = True
                    source[env, channel] = 1 if new else 2
                    continue
            if modes[channel] == 'default':
                observation[env, block] = default[block]
                source[env, channel] = reason + 4
            else:
                source[env, channel] = reason + 8
        if ends[env]:
            records[env].clear()
    return observation, age, source, usable, stored, stamps, seen, time


def check_frame(result, expected):
    for actual, ref in zip((*result[:4], *result.history), expected, strict=True):
        np.testing.assert_array_equal(actual, ref, strict=True)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_timeline(dtype, nenv):
    rng = np.random.default_rng(2800 + nenv)
    widths = (2, 1, 4, 3)
    modes = ('default', 'hold', 'invalid', 'hold')
    limits = np.array([2.25, 3.5, 1.25, 0.5], dtype)
    default = np.arange(-10, 0, dtype=dtype)
    records = [{} for _ in range(nenv)]
    clocks = [-np.inf] * nenv
    history = None
    rows = np.arange(nenv)
    time = rows.astype(dtype) + 10
    for step in range(10):
        time += 1
        if step == 4:
            time[::3] -= 2
        sample = rng.standard_normal((nenv, 10)).astype(dtype)
        timestamp = time[:, None] - rng.integers(-1, 6, (nenv, 4)).astype(dtype)
        valid = rng.random((nenv, 4)) < 0.6
        sample[::5, 4] = np.nan
        timestamp[1::4, 0] = -np.inf
        resets = [nenv - 1, 0, 0] if step in (3, 7) else []
        ends = (rows + step) % 13 == 4
        args = sample, timestamp, valid, time, widths, limits, modes, default
        expected = scalar_frame(step, records, clocks, *args, resets, ends)
        arrays = (sample, timestamp, valid, time, limits, default, ends, *(history or ()))
        before = [array.copy() for array in arrays]
        result = observation_validity(*args, history, reset_ids=resets, terminated=ends)
        check_frame(result, expected)
        for array, original in zip(arrays, before, strict=True):
            np.testing.assert_array_equal(array, original, strict=True)
            assert not any(np.shares_memory(array, output) for output in (*result[:4], *result.history))
        history = result.history


def frame(dtype, now, stamps, history=None, *, values=(11, 12, 13, 14, 15), **kwargs):
    return observation_validity(
        np.array([values], dtype), np.array([stamps], dtype), np.array([[stamp is not None for stamp in stamps]]),
        np.array([now], dtype), [2, 2, 1], np.array([2, 3, 1], dtype), ['hold', 'default', 'invalid'],
        np.array([-1, -2, -3, -4, -5], dtype), history, **kwargs,
    )


def test_never_then_simultaneous_then_missing(dtype):
    empty = frame(dtype, 0, [None] * 3)
    np.testing.assert_array_equal(empty.source, [[24, 20, 24]])
    np.testing.assert_array_equal(empty.age, [[np.inf] * 3])
    assert not empty.history.valid.any()
    full = frame(dtype, 1, [1] * 3, empty.history)
    np.testing.assert_array_equal(full.source, [[1, 1, 1]])
    assert full.valid.all()
    gap = frame(dtype, 1.5, [None] * 3, full.history)
    np.testing.assert_array_equal(gap.observation, [[11, 12, -3, -4, 0]])
    np.testing.assert_array_equal(gap.source, [[2, 4, 8]])
    np.testing.assert_array_equal(gap.valid, [[True, False, False]])
    np.testing.assert_array_equal(gap.history.sample, full.observation)


def test_expired_not_reused(dtype):
    first = frame(dtype, 7, [7, 2, 3])
    np.testing.assert_array_equal(first.source, [[1, 36, 40]])
    stale = frame(dtype, 10, [None] * 3, first.history)
    np.testing.assert_array_equal(stale.observation, [[0, 0, -3, -4, 0]])
    np.testing.assert_array_equal(stale.age, [[3, 8, 7]])
    np.testing.assert_array_equal(stale.source, [[40, 36, 40]])
    assert not stale.valid.any()
    assert stale.history.valid.all()
    fresh = frame(dtype, 11, [11] * 3, stale.history)
    assert fresh.valid.all()


def test_invalid_arrival_cannot_refresh_history(dtype):
    old = frame(dtype, 2, [2] * 3)
    result = observation_validity(
        np.full((1, 5), 99, dtype), np.full((1, 3), 3, dtype), np.zeros((1, 3), bool),
        np.array([3], dtype), [2, 2, 1], np.full(3, 2, dtype), ['hold'] * 3, np.zeros(5, dtype), old.history,
    )
    np.testing.assert_array_equal(result.source, [[2, 2, 2]])
    np.testing.assert_array_equal(result.age, [[1, 1, 1]])
    np.testing.assert_array_equal(result.observation, old.observation)
    np.testing.assert_array_equal(result.history.timestamp, old.history.timestamp)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_bad_component_rejects_whole_channel(dtype, bad):
    old = frame(dtype, 5, [5] * 3)
    result = frame(dtype, 6, [6, bad, 7], old.history, values=(99, bad, 8, 9, 10))
    np.testing.assert_array_equal(result.source, [[2, 4, 8]])
    np.testing.assert_array_equal(result.history.sample, old.observation)
    np.testing.assert_array_equal(result.history.timestamp, [[5, 5, 5]])
    np.testing.assert_array_equal(result.observation, [[11, 12, -3, -4, 0]])


def test_equal_replaces_older_ignored(dtype):
    old = frame(dtype, 5, [5] * 3)
    result = frame(dtype, 5.5, [4, 5, 5], old.history, values=(21, 22, 23, 24, 25))
    np.testing.assert_array_equal(result.source, [[2, 1, 1]])
    np.testing.assert_array_equal(result.observation, [[11, 12, 23, 24, 25]])
    np.testing.assert_array_equal(result.age, [[0.5, 0.5, 0.5]])


@pytest.mark.parametrize('rollback', [True, False])
def test_clear_before_arrival(dtype, rollback):
    old = frame(dtype, 8, [7, 8, 8])
    result = frame(dtype, 7.5 if rollback else 9, [None, 7, None], old.history, reset_ids=[] if rollback else [0])
    np.testing.assert_array_equal(result.source, [[24, 1, 24]])
    np.testing.assert_array_equal(result.history.sample, [[0, 0, 13, 14, 0]])
    np.testing.assert_array_equal(result.history.timestamp, [[0, 7, 0]])
    np.testing.assert_array_equal(result.history.valid, [[False, True, False]])


def test_terminal_view_precedes_clear(dtype):
    old = frame(dtype, 2, [2] * 3)
    final = frame(dtype, 3, [None, 3, 3], old.history, terminated=np.array([True]))
    np.testing.assert_array_equal(final.source, [[2, 1, 1]])
    np.testing.assert_array_equal(final.observation, old.observation)
    assert not any(array.any() for array in final.history[:3])
    after = frame(dtype, 3.5, [None] * 3, final.history)
    np.testing.assert_array_equal(after.source, [[24, 20, 24]])


def test_inclusive_age_limit_and_tail(dtype):
    time = np.full(129, 10, dtype)
    stamps = np.full((129, 1), 7, dtype)
    stamps[-1] = 8
    limit = np.array([2], dtype)
    values = np.arange(1, 130, dtype=dtype)[:, None]
    result = observation_validity(values, stamps, np.ones_like(stamps, bool), time, [1], limit, ['hold'], limit)
    count = np.count_nonzero(abs(time[:, None] - stamps - limit) < 16 * np.finfo(np.float32).eps * (limit + 1))
    assert count == 1 and count <= 0.01 * stamps.size
    np.testing.assert_array_equal(result.source[:, 0], [40] * 128 + [1])
    np.testing.assert_array_equal(result.observation[:, 0], [0] * 128 + [129])


@pytest.fixture(params=['level1', 'level2'])
def launches(request, monkeypatch, tmp_path):
    import nki
    from neuron_sim.sensors.observation.observation_validity import kernel as device
    calls = []
    if request.param == 'level2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support.compiled import compile_trn2

    def launch(kernel, *args):
        assert kernel.sbuf_peak <= device.conv.CAPACITY
        if request.param == 'level1':
            outputs = nki.simulate(kernel.function)(*args)
        else:
            folder = tmp_path / str(len(calls))
            folder.mkdir()
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
        assert len(outputs) == 8
        for index in (3, 6):
            assert outputs[index].dtype == np.int32
            assert np.isin(outputs[index], (0, 1)).all()
        assert outputs[2].dtype == np.int32 and np.all((outputs[2] > 0) & (outputs[2] < 64))
        calls.append((args, outputs))
        return outputs

    monkeypatch.setattr(device.conv.Kernel, 'simulate_batch', launch)
    return calls


def check(launches, args, history=None, expected_history=None, **kwargs):
    from neuron_sim.sensors.observation.observation_validity import kernel as device
    before = len(launches)
    expected = reference(*args, expected_history, **kwargs)
    actual = device.observation_validity(*args, history, **kwargs)
    assert len(launches) - before == (len(args[0]) + 127) // 128
    for result, target in zip((*actual[:4], *actual.history), (*expected[:4], *expected.history), strict=True):
        np.testing.assert_array_equal(result, target, strict=True)
    return actual, expected


def inputs(nenv):
    time = np.arange(nenv, dtype=np.float32) + 10
    sample = np.arange(6 * nenv, dtype=np.float32).reshape(nenv, 6) + 0.25
    stamps = np.repeat(time[:, None], 3, axis=1)
    return (sample, stamps, np.ones_like(stamps, bool), time, (2, 1, 3), np.array([2, 3, 1], np.float32),
            ('hold', 'default', 'invalid'), np.arange(-6, 0, dtype=np.float32))


@pytest.mark.simulator
@pytest.mark.compiled
def test_expiry_boundary(launches):
    args = inputs(1)
    args[1][0] = [8, np.nextafter(np.float32(7), np.float32(0)), 9.25]
    actual, _ = check(launches, args)
    np.testing.assert_array_equal(actual.source, [[1, 36, 1]])
    assert actual.history.valid.all()


@pytest.mark.simulator
@pytest.mark.compiled
def test_bad_arrivals(launches):
    args = inputs(7)
    args[0][:3, 1] = [np.nan, -np.inf, np.inf]
    args[0][4, 5] = np.nan
    args[1][:4, 1] = [np.nan, np.inf, -np.inf, 14]
    actual, _ = check(launches, args)
    np.testing.assert_array_equal(actual.source[:3, 0], 24)
    np.testing.assert_array_equal(actual.source[:4, 1], 20)
    assert np.isposinf(actual.age[4, 2])


def prior(args):
    sample, stamps, valid, time = args[:4]
    return SampleHistory(-sample, stamps - 1, valid.copy(), time - 1)


@pytest.mark.simulator
@pytest.mark.compiled
def test_missing_and_corrupt_history(launches):
    args = inputs(7)
    history = prior(args)
    history.sample[1, 0] = np.nan
    history.timestamp[2, 1] = -np.inf
    history.timestamp[3, 2] += 2
    history.timestamp[4] -= 4
    args[2][:] = False
    actual, _ = check(launches, args, history, history)
    np.testing.assert_array_equal(actual.source[0], [2, 4, 8])
    np.testing.assert_array_equal(actual.source[4], [40, 36, 40])


@pytest.mark.simulator
@pytest.mark.compiled
def test_order_and_equal_replacement(launches):
    args = inputs(7)
    history = prior(args)
    args[1][:] -= [2, 1, 0]
    args[0][1, 2] = np.inf
    actual, _ = check(launches, args, history, history)
    np.testing.assert_array_equal(actual.source[0], [2, 1, 1])
    np.testing.assert_array_equal(actual.history.sample[0, :2], history.sample[0, :2])


@pytest.mark.simulator
@pytest.mark.compiled
def test_reset_rollback_termination(launches):
    args = inputs(7)
    history = prior(args)
    history.time[2] += 2
    args[2][:, :2] = False
    ends = np.arange(7) == 3
    actual, _ = check(launches, args, history, history, reset_ids=[1, 1, 6], terminated=ends)
    np.testing.assert_array_equal(actual.source[:, 0], [2, 24, 24, 2, 2, 2, 24])
    assert actual.valid[3, 2] and not actual.history.valid[3].any()


@pytest.mark.simulator
@pytest.mark.compiled
def test_three_frames_tail(launches):
    actual = expected = None
    for step in range(3):
        args = inputs(129)
        args[0][:] += 1000 * step
        args[3][:] += step
        args[1][:] += step
        if step:
            args[2][:, 0] = False
            args[2][::3, 1] = False
        ends = (np.arange(129) == 127) & (step == 1)
        actual, expected = check(launches, args, actual.history if step else None,
                                 expected.history if step else None, terminated=ends,
                                 reset_ids=[0, 126] if step == 2 else ())
        if step:
            for batch in range(2):
                previous = launches[-4 + batch][1]
                current = launches[-2 + batch][0]
                for old, new in zip(current[6:10], previous[4:], strict=True):
                    np.testing.assert_array_equal(old, new, strict=True)
            np.testing.assert_array_equal(actual.observation[128, :2], [768.25, 769.25])
    np.testing.assert_array_equal(actual.source[126:, 0], [24, 24, 2])
