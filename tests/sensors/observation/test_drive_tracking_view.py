"""Compare independent, continuously fed tracking histories at both NKI levels."""

from contextlib import nullcontext
from itertools import count
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.sensors.observation.drive_tracking_view.reference import DriveEvents, drive_tracking_view
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def events(dtype, times=(), values=(), ids=None):
    if ids is None:
        ids = np.zeros(len(times), int)
    return DriveEvents(np.array([ids], int), np.array([times], dtype), np.array([values], dtype))


def check(actual, expected, dtype):
    actual = np.asarray(actual)
    expected = np.asarray(expected, np.float64)
    assert actual.dtype == dtype and actual.shape == expected.shape
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    finite = np.isfinite(expected)
    error = abs(actual[finite].astype(np.float64) - expected[finite])
    ratio = error / (16 * np.finfo(dtype).eps * (abs(expected[finite]) + 1))
    assert np.all(ratio <= 1)


def test_step_delayed_command(dtype):
    result = drive_tracking_view(events(dtype, [1], [3]), events(dtype, [0, 2, 5], [-1, -1, -1]),
                                 1, band=0.25, hold=1)
    stats = result.state.current[0, 0]
    check(stats, [1, 3, 4, 16, 64, 0, np.nan, 1, np.nan], dtype)
    check(result.state[2:6], [[[4]], [[16]], [[64]], [[0]]], dtype)
    assert result.completed[0, 0] == ()


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize(('hold', 'arrival'), [(0, 1.5), (0.75, 1.5), (1.25, np.nan)])
def test_ramp_crosses_entire_band(dtype, sign, hold, arrival):
    result = drive_tracking_view(events(dtype, [0], [2 * sign]), events(dtype, [0, 5], [0, 5 * sign]),
                                 1, band=0.5, hold=hold)
    check(result.state.current[0, 0], [0, 2 * sign, 5, 6.5, 35 / 3, 3, arrival, sign, np.nan], dtype)
    check(result.state[2:6], [[[5]], [[6.5]], [[35 / 3]], [[3]]], dtype)


def test_rewrites_between_samples(dtype):
    commands = events(dtype, [5, 2, 0, 2], [7, 99, 2, 4])
    result = drive_tracking_view(commands, events(dtype, [6, 0], [6, 0]), 1, band=0.5, hold=0.375)
    first, second = result.completed[0, 0]
    check(first, [0, 2, 2, 2, 8 / 3, 0, 1.5, 1, 1.5], dtype)
    check(second, [2, 4, 3, 2.5, 3, 1, 1.5, 1, np.nan], dtype)
    check(result.state.current[0, 0], [5, 7, 1, 1.5, 7 / 3, 0, np.nan, 1, np.nan], dtype)
    check(result.state[2:6], [[[6]], [[6]], [[8]], [[1]]], dtype)


def test_band_exit_restarts_hold_then_latches(dtype):
    samples = events(dtype, [0, 1, 2, 3, 4, 6, 7], [0, 2, 0, 2, 2, 2, 0])
    state = drive_tracking_view(events(dtype, [0], [2]), samples, 1, band=0.5, hold=1).state
    check(state.current[0, 0], [0, 2, 7, 4, 16 / 3, 0, 2.75, 1, np.nan], dtype)


@pytest.mark.parametrize('gap', [np.nan, np.inf])
def test_gap_breaks_hold_and_interpolation(dtype, gap):
    samples = events(dtype, [0, 1, 2, 9, 11], [1, 1, gap, 1, 1])
    state = drive_tracking_view(events(dtype, [0], [1]), samples, 1, band=0, hold=1.5).state
    check(state.current[0, 0], [0, 1, 3, 0, 0, 0, 9, 0, 9], dtype)
    check(state[2:6], [[[3]], [[0]], [[0]], [[0]]], dtype)


def test_command_in_gap_and_unmatched_drive(dtype):
    commands = events(dtype, [1, 4, 0, np.nan], [8, 3, -8, np.nan], [1, 1, 0, -1])
    samples = events(dtype, [0, 0, 2, 3, 6, 8, 9, 0], [4, -7, np.nan, -7, 5, 3, 100, 0],
                     [1, 0, 1, 0, 1, 1, 2, -1])
    result = drive_tracking_view(commands, samples, 3, band=0.5, hold=0.25)
    check(result.state[2:6], [[[3, 2, 0]], [[3, 2, 0]], [[3, 8 / 3, 0]], [[0, 0, 0]]], dtype)
    check(result.state.current[0, 1], [4, 3, 2, 2, 8 / 3, 0, 3.5, -1, 7.5], dtype)
    check(result.completed[0, 1][0], [1, 8, 0, 0, 0, 0, np.nan, np.nan, np.nan], dtype)
    assert result.state.current[0, 2] is None


def test_chunked_async_preserves_all_fields(dtype):
    commands = events(dtype, [0, 1, 2.5, 7, 12], [3, -1, 2, 0, 10])
    samples = events(dtype, [0, 2, 3, 4, 5, 6, 9, 10], [0, 1, 2, 2, np.nan, 4, -2, 1])
    whole = drive_tracking_view(commands, samples, 1, band=0.25, hold=0.5)
    state = None
    closed = ()
    for cmd_slice, actual_slice in [(slice(2), slice(1)), (slice(2, 4), slice(0)),
                                    (slice(4, 5), slice(1, 3)), (slice(0), slice(3, 5)),
                                    (slice(0), slice(5, None))]:
        chunk = drive_tracking_view(DriveEvents(*(field[:, cmd_slice] for field in commands)),
                                    DriveEvents(*(field[:, actual_slice] for field in samples)),
                                    1, band=0.25, hold=0.5, state=state)
        state = chunk.state
        closed += chunk.completed[0, 0]
    for actual, expected in zip(state[:6], whole.state[:6], strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(state.current[0, 0], whole.state.current[0, 0], strict=True)
    np.testing.assert_array_equal(closed, whole.completed[0, 0], strict=True)
    assert state.pending[0, 0] == whole.state.pending[0, 0] == ((12, 10),)


def test_local_reset_no_episode_bridge(dtype):
    env = np.arange(129)
    level = env.astype(dtype) + 1
    reset = np.isin(env, [0, 7, 128])

    def batch(times, values):
        return DriveEvents(np.zeros((129, len(times)), int), np.tile(np.array(times, dtype), (129, 1)),
                           np.stack(values, axis=1))

    commands = batch([0, 4], [level, -level])
    before = drive_tracking_view(commands, batch([0, 1, 2], [level * 0, level, level]),
                                 1, band=0.25, hold=0.5).state
    empty = events(dtype)
    result = drive_tracking_view(DriveEvents(*(np.tile(field, (129, 1)) for field in empty)),
                                 batch([3, 5], [level, level]), 1, band=0.25, hold=0.5,
                                 state=before, reset=reset)
    scale = np.where(reset, 0, level.astype(np.float64))
    check(result.state.duration[:, 0], np.where(reset, 0, 5), dtype)
    check(result.state.absolute_error[:, 0], scale * 2.5, dtype)
    check(result.state.squared_error[:, 0], scale**2 * (4 + 1 / 3), dtype)
    for row in env:
        assert before.pending[row, 0] == ((4, -level[row]),)
        assert before.time[row, 0] == 2
        assert result.state.pending[row, 0] == ()
        if reset[row]:
            assert result.completed[row, 0] == () and result.state.current[row, 0] is None
        else:
            assert result.state.current[row, 0].target == -level[row]
            assert np.isnan(result.state.current[row, 0].arrival)
            check(result.completed[row, 0][0].arrival, 1 - 0.25 / int(level[row]), dtype)


def test_reset_restarts_clock_and_hold(dtype):
    command = events(dtype, [0], [1])
    state = drive_tracking_view(command, events(dtype, [0, 2], [1, 1]), 1, band=0, hold=1).state
    new = drive_tracking_view(command, events(dtype, [0, 0.5], [1, 1]), 1, band=0, hold=1,
                              state=state, reset=[True]).state
    assert state.current[0, 0].arrival == 0
    check(new.current[0, 0], [0, 1, 0.5, 0, 0, 0, np.nan, 0, 0], dtype)


def test_boundary_rewrite_restarts_partial_hold(dtype):
    state = drive_tracking_view(events(dtype, [0], [1]), events(dtype, [0, 1], [1, 1]),
                                1, band=0, hold=1.5).state
    rewrite = drive_tracking_view(events(dtype, [1], [9]), events(dtype), 1, band=0, hold=1.5, state=state)
    check(rewrite.completed[0, 0][0], [0, 1, 1, 0, 0, 0, np.nan, 0, 0], dtype)
    latest = drive_tracking_view(events(dtype, [1], [1]), events(dtype, [2], [1]),
                                 1, band=0, hold=1.5, state=rewrite.state)
    assert latest.completed[0, 0] == ()
    check(latest.state.current[0, 0], [1, 1, 1, 0, 0, 0, np.nan, 0, 1], dtype)
    check(latest.state[2:6], [[[2]], [[0]], [[0]], [[0]]], dtype)


@pytest.mark.parametrize('case', ['id', 'time', 'target', 'duplicate', 'late', 'hold', 'band'])
def test_invalid_events(dtype, case):
    state = drive_tracking_view(events(dtype), events(dtype, [0], [0]), 1, band=0, hold=0).state
    commands = events(dtype, [-1 if case == 'late' else 1], [np.inf if case == 'target' else 2],
                      [1 if case == 'id' else 0])
    samples = events(dtype, [1, {'time': np.nan, 'duplicate': 1}.get(case, 2)], [0, 1])
    with pytest.raises(ValueError):
        drive_tracking_view(commands, samples, 1, band=-1 if case == 'band' else 0,
                            hold=np.inf if case == 'hold' else 0, state=state)


TOL = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=['nki', 'trn2'])
def execute(request, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    batches = count()
    if request.param == 'trn2':
        compiler = compiled.fresh()

    def run(kernel, commands, samples, **kwargs):
        simulate = kernel.simulate_batch

        def launch(*inputs):
            if request.param == 'nki':
                result = simulate(*inputs)
            else:
                folder = tmp_path / str(next(batches))
                folder.mkdir()
                neff, result = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder),
                                                     simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            history, records, invalid = result
            for mask in (history[:, :, 6], records[:, :, 0::13], records[:, :, 3::13], invalid):
                assert np.isin(mask, (0., 1.)).all()
            return result

        witness = _testing.simulator_only() if request.param == 'nki' else nullcontext()
        with witness, patch.object(kernel, 'simulate_batch', launch):
            return kernel.run(commands, samples, **kwargs)

    return run


def _compare(actual, expected):
    ratios = []

    def compare(values, reference, exact=()):
        values, reference = np.asarray(values), np.asarray(reference)
        assert values.shape == reference.shape and values.dtype == reference.dtype == np.float32
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(values[~finite], reference[~finite])
        assert np.isfinite(values[finite]).all()
        for index in exact:
            np.testing.assert_array_equal(values[index], reference[index])
        error = abs(values[finite].astype(float) - reference[finite])
        ratios.append((error / (TOL * (abs(reference[finite].astype(float)) + 1))).max(initial=0.))
        assert ratios[-1] <= 1, (values, reference)

    compare(actual.state[:6], expected.state[:6], (0, 1))
    for got, want in zip((*actual.state[6:], actual.completed), (*expected.state[6:], expected.completed), strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == object
    for index in np.ndindex(expected.state.time.shape):
        current, reference = actual.state.current[index], expected.state.current[index]
        assert (current is None) == (reference is None)
        if reference is not None:
            compare(current, reference, (0, 1, 7))
        assert actual.state.pending[index] == expected.state.pending[index]
        for closed, wanted in zip(actual.completed[index], expected.completed[index], strict=True):
            compare(closed, wanted, (0, 1, 7))


def _stream(nenv, entries):
    fields = []
    for column, dtype in enumerate((np.int32, np.float32, np.float32)):
        values = np.empty((nenv, len(entries)), dtype)
        for slot, entry in enumerate(entries):
            values[:, slot] = entry[column]
        fields.append(values)
    return DriveEvents(*fields)


def _sequence(execute, frames, *, nenv=1, nu=1, band=.5, hold=.375, capacity=4):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.drive_tracking_view import kernel as tracking
    kernel = tracking.build(nu, command_slots=capacity, sample_slots=max(len(frame[1]) for frame in frames))
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    history = reference = None
    for inputs, observations, reset in frames:
        commands, samples = _stream(nenv, inputs), _stream(nenv, observations)
        params = dict(band=band, hold=hold, reset=reset)
        expected = drive_tracking_view(commands, samples, nu, state=reference, **params)
        actual = execute(kernel, commands, samples, state=history, **params)
        _compare(actual, expected)
        history, reference = actual.state, expected.state
    return actual


@pytest.mark.simulator
@pytest.mark.compiled
def test_unsorted_rewrites(execute):
    result = _sequence(execute, [([(0, 5, 7), (0, 2, 99), (0, 0, 2), (0, 2, 4)],
                                  [(0, 6, 6), (0, 0, 0)], False)])
    assert len(result.completed[0, 0]) == 2


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('hold', [.75, 1.25])
def test_crossing_and_unconfirmed(execute, hold):
    sign = np.where(np.arange(7) % 2, -1, 1)
    result = _sequence(execute, [([(0, 0, 2 * sign)], [(0, 0, 0), (0, 5, 5 * sign)], False)],
                       nenv=7, hold=hold, capacity=1)
    assert np.isnan(result.state.current[0, 0].arrival) == (hold > 1)


@pytest.mark.simulator
@pytest.mark.compiled
def test_gap_interrupts_hold(execute):
    gap = [np.nan, np.inf, -np.inf]
    _sequence(execute, [([(0, 0, 2)], [(0, 0, 2), (0, .25, 2)], False),
                        ([], [(0, .5, gap), (0, 1, 2)], False),
                        ([], [(0, 2, 2), (0, 4, -1)], False)], nenv=3, capacity=1)


@pytest.mark.simulator
@pytest.mark.compiled
def test_pending_ties_and_same_sample(execute):
    _sequence(execute, [([(0, 5, 1), (0, 0, 3), (0, 3, -4)], [(0, 0, 0)], False),
                        ([(0, 0, 0), (0, 3, 4)], [], False),
                        ([], [(0, 4, 6)], False),
                        ([(0, 4, 6)], [(0, 7, 0)], False)], hold=0)


@pytest.mark.simulator
@pytest.mark.compiled
def test_rewrite_in_gap(execute):
    _sequence(execute, [([(0, -1, 3)], [(0, 0, 1), (0, 1, np.nan)], False),
                        ([(0, 2, -2), (0, 3, 0)], [(0, 4, 1), (0, 6, -2)], False)], capacity=2)


@pytest.mark.simulator
@pytest.mark.compiled
def test_dynamic_ids_and_local_reset(execute):
    env = np.arange(129)
    drive = env % 2
    reset = env % 3 == 2
    shift = np.where(reset, -10, 0)
    present = np.where(env % 5, 1 - drive, -1)
    _sequence(execute, [([(drive, 0, 2), (1 - drive, 0, -1), (drive, 3, 7)],
                         [(drive, 0, 0), (drive, 2, 3), (1 - drive, 1, -2)], False),
                        ([(present, 2 + shift, 4), (drive, 3.5 + shift, -3)],
                         [(1 - drive, 4 + shift, 5), (drive, 5 + shift, env / 100), (-1, np.nan, np.nan)], reset),
                        ([(drive, 6, 1)], [(drive, 7, 0), (1 - drive, 8, 3)], False)], nenv=129, nu=2)


@pytest.mark.simulator
@pytest.mark.compiled
def test_clock_validation(execute):
    from neuron_sim.sensors.observation.drive_tracking_view import kernel as tracking
    kernel = tracking.build(1, command_slots=1, sample_slots=2)
    with pytest.raises(ValueError, match='non-increasing'):
        execute(kernel, _stream(1, []), _stream(1, [(0, 1, 0), (0, 1, 1)]), band=0, hold=0)
