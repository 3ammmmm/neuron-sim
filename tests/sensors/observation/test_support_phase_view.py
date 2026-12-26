"""Independent event schedules and left-interval integrals for support phases.

Compare every committed frame, including pulses and retained history, to the reference.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sensors.observation.support_phase_view.reference import support_phase_view
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check_thresholds(dtype, loads, dwell_checks=()):
    if dtype == np.float32:
        values = np.asarray(loads, dtype).astype(np.float64)
        checks = [(values, 7), (values, 3), *dwell_checks]
        near = sum(np.count_nonzero(abs(np.asarray(points) - limit) < 16 * np.finfo(dtype).eps * (abs(limit) + 1))
                   for points, limit in checks)
        assert near == 0


def check_view(result, dtype, contact, touchdown, liftoff, support, air, period, duty):
    shape = np.shape(contact)
    for actual, expected in (
        (result.contact, contact), (result.touchdown, touchdown), (result.liftoff, liftoff),
        (result.cycle_valid, np.asarray(period) > 0),
    ):
        np.testing.assert_array_equal(actual, np.broadcast_to(expected, shape), strict=True)
    peak = 0.0
    for actual, expected in (
        (result.support_time, support), (result.air_time, air), (result.period, period), (result.duty_factor, duty),
    ):
        assert actual.shape == shape and actual.dtype == dtype
        reference = np.broadcast_to(np.asarray(expected, np.float64), shape)
        if dtype == np.float64:
            np.testing.assert_array_equal(actual, reference)
        else:
            bound = 16 * np.finfo(np.float32).eps * (abs(reference) + 1)
            ratio = np.abs(actual.astype(np.float64) - reference) / bound
            assert np.all(ratio <= 1)
            np.testing.assert_array_equal(actual[reference == 0], 0)
            peak = max(peak, ratio.max())
    return peak


def test_only_complete_cycles(dtype):
    schedule = [
        (0, 0, False, '-', 0, 0, 0, 0),
        (2, 4, False, '-', 0, 2, 0, 0),
        (3, 9, True, '+', 0, 0, 0, 0),
        (7, 5, True, '-', 4, 0, 0, 0),
        (8, 0, False, 'x', 0, 0, 0, 0),
        (10, 5, False, '-', 0, 2, 0, 0),
        (11, 9, True, '+', 0, 0, 8, 5 / 8),
        (13, 0, False, 'x', 0, 0, 8, 5 / 8),
        (18, 0, False, '-', 0, 5, 8, 5 / 8),
        (27, 9, True, '+', 0, 0, 16, 1 / 8),
    ]
    state = None
    for time, load, contact, event, support, air, period, duty in schedule:
        state = support_phase_view(np.array([[load]], dtype), time, 7, 3, state=state)
        check_view(state, dtype, [[contact]], event == '+', event == 'x', support, air, period, duty)
    check_thresholds(dtype, [row[1] for row in schedule])


def test_rejected_pulses_and_hysteresis(dtype):
    times = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 17, 18, 21]
    loads = [0, 7.01, 6.99, 7.01, 7.02, 6.99, 8, 8, 9, 2.99, 3.01, 2.99, 2, 8, 8]
    state = None
    for time, load in zip(times, loads, strict=True):
        state = support_phase_view(np.array([[load]], dtype), time, 7, 3, 1.5, state=state)
        contact = 10 <= time < 17 or time == 21
        support = time - 10 if 10 <= time < 17 else 0
        air = time if time < 10 else (1 if time == 18 else 0)
        check_view(state, dtype, [[contact]], time in (10, 21), time == 17, support, air,
                   11 if time == 21 else 0, 7 / 11 if time == 21 else 0)
    check_thresholds(dtype, loads, [([0, 1, 2, 3], 1.5)])


def test_inclusive_limits_and_dwell():
    state = None
    for time, load in enumerate([7., 7., 7., 3., 3., 3.]):
        state = support_phase_view(np.array([[load]]), time, 7, 3, 2, state=state)
        assert state.touchdown.item() == (time == 2)
        assert state.liftoff.item() == (time == 5)
        assert state.pending.item() == (time in (0, 1, 3, 4))
        assert state.pending_time.item() == (time in (1, 4))
        assert not state.cycle_valid.item()


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_staggered_interval_integrals(dtype, nenv):
    rows = np.arange(nenv)[:, None]
    ends = np.arange(3)[None, :]
    start = (rows + ends) % 4
    stop = start + 2 + ends
    restart = stop + 1 + rows % 3
    frames = np.arange(13)[:, None, None]
    on = ((frames >= start) & (frames < stop)) | (frames >= restart)
    times = (np.array([0, 2, 3, 7, 8, 12, 14, 15, 21, 22, 26, 31, 34])[:, None, None]
             * (rows + 1) / 64 + ends * 2).astype(dtype)
    intervals = np.diff(times.astype(np.float64), axis=0)
    inside = (frames[:-1] >= start) & (frames[:-1] < restart)
    lengths = (intervals * inside).sum(axis=0)
    integrals = (intervals * inside * on[:-1]).sum(axis=0)
    state = None
    peak = 0.0
    near = 0
    for index, now in enumerate(times):
        load = np.where(on[index], 9 + ends, 1 + ends).astype(dtype)
        high, low = np.arange(3) + 7, np.arange(3) + 3
        for limit in (high, low):
            near += np.count_nonzero(abs(load - limit) < 16 * np.finfo(np.float32).eps * (abs(limit) + 1))
        state = support_phase_view(load, now, high, low, state=state)
        closed = index >= restart
        phase_start = np.select([closed, index >= stop, index >= start], [restart, stop, start], default=0)
        age = (intervals[:index] * (frames[:index] >= phase_start)).sum(axis=0)
        error = check_view(state, dtype, on[index], (index == start) | (index == restart), index == stop,
                           age * on[index], age * ~on[index], lengths * closed, integrals / lengths * closed)
        peak = max(peak, error)
    if dtype == np.float32:
        assert near <= on.size * 0.01


def test_skip_pause_and_resume(dtype):
    loads = np.full((2, 2), 9, dtype)
    state = support_phase_view(loads, [1, 5], 7, 3, [1.5, 3.5], sampled=[[True, False], [True, True]])
    gap = support_phase_view(np.full_like(loads, np.nan), [4, 25], 7, 3, [1.5, 3.5], state=state,
                             active=[True, False], sampled=[[False, False], [True, True]])
    np.testing.assert_array_equal(gap.initialized, [[True, False], [True, True]])
    np.testing.assert_array_equal(gap.pending_time, [[3, 0], [0, 0]])
    assert not gap.touchdown.any()
    first = support_phase_view(loads, [6, 26], 7, 3, [1.5, 3.5], state=gap)
    check_view(first, dtype, [[True, False], [False, False]], [[True, False], [False, False]], False,
               0, [[0, 0], [1, 1]], 0, 0)
    next_frame = support_phase_view(loads, [11, 28], 7, 3, [1.5, 3.5], state=first)
    check_view(next_frame, dtype, [[True, True], [True, False]], [[False, True], [True, False]], False,
               [[5, 0], [0, 0]], [[0, 0], [0, 3]], 0, 0)
    check_thresholds(dtype, loads, [([0, 1, 3, 5], 1.5), ([0, 1, 3, 5], 3.5)])


def test_reset_during_pending_touchdown(dtype):
    load = np.full((3, 1), 9, dtype)
    state = support_phase_view(load, 10, 7, 3, 2.5)
    state = support_phase_view(load, 12, 7, 3, 2.5, state=state)
    reset = support_phase_view(load, 13, 7, 3, 2.5, state=state, active=[True, False, True], reset_ids=[0, 1])
    np.testing.assert_array_equal(reset.pending[:, 0], [True, False, False])
    np.testing.assert_array_equal(reset.pending_time, 0)
    np.testing.assert_array_equal(reset.touchdown[:, 0], [False, False, True])
    resumed = support_phase_view(load, 15, 7, 3, 2.5, state=reset)
    np.testing.assert_array_equal(resumed.pending_time[:, 0], [2, 0, 0])
    np.testing.assert_array_equal(resumed.contact[:, 0], [False, False, True])
    assert not resumed.touchdown.any()
    check_thresholds(dtype, load, [([0, 2, 3], 2.5)])


def test_reset_before_resume_and_snapshot_isolation(dtype):
    state = None
    for time, load in [(4, 9), (7, 0), (12, 9)]:
        state = support_phase_view(np.full((129, 2), load, dtype), time, 7, 3, state=state)
    snapshot = [value.copy() for value in state]
    active = np.ones(129, bool)
    active[[1, 128]] = False
    times = np.full(129, 14, dtype)
    times[[0, 128]] = 0
    loads = np.zeros((129, 2), dtype)
    loads[0, 1] = 9
    reset = support_phase_view(loads, times, 7, 3, state=state, active=active, reset_ids=[128, 0])
    for previous, saved, current in zip(state, snapshot, reset, strict=True):
        np.testing.assert_array_equal(previous, saved)
        assert not np.shares_memory(previous, current)
        assert not current[128].any()
    np.testing.assert_array_equal(reset.touchdown[0], [False, True])
    assert not reset.touchdown[1:].any() and not reset.liftoff[:2].any()
    assert reset.liftoff[2:128].all()
    assert not reset.cycle_valid[[0, 128]].any()
    np.testing.assert_array_equal(reset.period[1:128], 8)
    np.testing.assert_array_equal(reset.duty_factor[1:128], 3 / 8)
    resumed = support_phase_view(loads, times + 1, 7, 3, state=reset)
    assert resumed.liftoff[1].all()
    np.testing.assert_array_equal(resumed.last_support[1], 1)
    np.testing.assert_array_equal(resumed.air_time[128], 0)
    assert not resumed.cycle_valid[128].any()
    check_thresholds(dtype, [0, 9])


@pytest.mark.parametrize('kwargs', [dict(high=3), dict(low=8), dict(min_duration=-1), dict(active=[1]),
                                    dict(sampled=[True]), dict(time=np.nan), dict(time=1), dict(reset_ids=[0.5])])
def test_invalid_frame(kwargs):
    load = np.ones((1, 1))
    state = support_phase_view(load, 2, 7, 3)
    with pytest.raises(ValueError):
        support_phase_view(load, state=state, **(dict(time=3, high=7, low=3) | kwargs))


LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=['nki', 'trn2'])
def backend(request, tmp_path):
    if request.param == 'trn2':
        compiler = compiled.fresh()
        compile_neff = compiler._compile_bir_to_neff

        def measure(graph, options, inputs):
            args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
            return compile_neff(graph, replace(options, neuronx_cc_args=args), inputs)

        compiler._compile_bir_to_neff = measure

    def run(kernel, index, *args):
        from neuron_sim.runtime import conv as _conv
        if request.param == 'nki':
            result = _conv.Kernel.simulate_batch(kernel, *args)
        else:
            folder = tmp_path / str(index)
            folder.mkdir()
            neff, result = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
            assert stats['instructions']['DMA'] <= kernel.instructions['DMA']
        history, flags = result
        assert history.dtype == np.float32 and flags.dtype == np.int32
        assert ((flags == 0) | (flags == 1)).all()
        return result

    return run


def compare(actual, expected):
    assert actual._fields == expected._fields
    worst = (0., 0, '')
    for name, got, want in zip(actual._fields, actual, expected, strict=True):
        assert got.dtype == want.dtype and got.shape == want.shape
        if want.dtype == bool:
            np.testing.assert_array_equal(got, want, err_msg=name)
            continue
        assert np.isfinite(got).all() and np.isfinite(want).all()
        np.testing.assert_array_equal(got[want == 0], 0, err_msg=name)
        reference = want.astype(np.float64)
        ratio = abs(got - reference) / (LIMIT * (abs(reference) + 1))
        env = np.unravel_index(ratio.argmax(), ratio.shape)[0]
        assert ratio.max() <= 1, (name, env, ratio.max())
        worst = max(worst, (float(ratio.max()), int(env), name))
    return worst


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize(('case', 'nenv', 'pattern'), [
    ('initial', 1, '09900'),
    ('pulse', 7, '0959950550099'),
    ('history', 7, '099000990099'),
    ('gaps', 9, '099990000999'),
    ('reset', 7, '09900999900'),
    ('async', 129, '00999000999'),
    ('edges', 129, '99900099'),
])
def test_stream(backend, case, nenv, pattern, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.support_phase_view.kernel import SupportStream, build
    ends = 3
    kernel = build(ends)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    stream = SupportStream(kernel, nenv)
    launches = 0

    def launch(*args):
        nonlocal launches
        result = backend(kernel, launches, *args)
        launches += 1
        return result

    monkeypatch.setattr(kernel, 'simulate_batch', launch)
    env, end = np.indices(stream.shape)
    clock = np.zeros(stream.shape, np.float32)
    sequence = np.array(list(pattern), np.float32)
    state = None
    worst = (0., 0, '')
    near = 0
    for step, level in enumerate(sequence):
        load = np.full(stream.shape, level, np.float32)
        high = np.array([7, 7.5, 8], np.float32)
        low = np.array([3, 2.5, 2], np.float32)
        dwell = np.array([.4, .5, .6], np.float32)
        active = np.ones(nenv, bool)
        sampled = np.ones(stream.shape, bool)
        reset = ()
        clock += (8 + (env + 3 * end + step) % 7) / 8
        if case == 'async':
            load = sequence[(step + env + end) % len(sequence)]
            active = (env[:, 0] + step) % 11 != 0
            sampled = (env + end + step) % 13 != 0
        elif case == 'gaps':
            active[::2] = step not in (2, 3, 6)
            sampled[:, 1] = step not in (0, 2, 3, 6, 7)
            sampled[1::2, 2] = step not in (4, 5, 6)
        elif case == 'reset' and step == 7:
            reset = [1, 5]
            clock[reset] = 0
            active[5] = False
            sampled[1, 0] = False
        elif case == 'edges':
            load[128, 0] = high[0] if level else low[0]
            load[127, 1] = high[1] - .001 if level else low[1] + .001
            clock[128, 0] = step * .4
            dwell[2] = 0
            load[:-1, 2] = 5
            load[128, 2] = (9, 0, 9, 0, 9, 0, 9, 5)[step]
            clock[128, 2] = (0, 0, 1, 2, 2, 3, 5, 6)[step]
        load[~(active[:, None] & sampled)] = np.nan
        options = dict(active=active, sampled=sampled, reset_ids=reset)
        contact = np.zeros(stream.shape, bool) if state is None else state.contact.copy()
        if reset:
            contact[reset] = False
        threshold = np.where(contact, low, high)
        near += np.count_nonzero(abs(load - threshold) < LIMIT * (abs(threshold) + 1))
        candidate = np.where(contact, load <= low, load >= high)
        age = np.zeros_like(clock)
        if state is not None:
            age = np.where(state.pending, state.pending_time + (clock - state.last_time), 0)
            if reset:
                age[reset] = 0
        near += np.count_nonzero(candidate & (abs(age - dwell) < LIMIT * (dwell + 1)))
        state = support_phase_view(load, clock, high, low, dwell, state=state, **options)
        current = stream.current
        before = tuple(bank.copy() for bank in stream.banks[current])
        actual = stream.step(load, clock, high, low, dwell, **options)
        assert stream.current == 1 - current
        for original, value in zip(before, stream.banks[current], strict=True):
            np.testing.assert_array_equal(value, original)
        worst = max(worst, compare(actual, state))
        if case == 'initial':
            assert actual.touchdown.all() == (step == 2)
            assert not actual.cycle_valid.any() and not actual.period.any()
        if case == 'edges':
            assert actual.cycle_valid[128, 2] == (step >= 6)
        if case == 'history' and step >= 7:
            assert actual.cycle_valid.all()
            if step == 7:
                settled = actual
            elif step < 11:
                np.testing.assert_array_equal(actual.period, settled.period)
                np.testing.assert_array_equal(actual.duty_factor, settled.duty_factor)
    assert near <= .01 * nenv * ends * len(pattern)
    assert launches == len(pattern) * ((nenv + 127) // 128)
