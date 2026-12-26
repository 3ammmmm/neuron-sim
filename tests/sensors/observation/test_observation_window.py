"""Run identical dynamic histories through the simulator and trn2 lowering."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sensors.observation.observation_history.reference import observation_history
from neuron_sim.sensors.observation.observation_window.reference import observation_window
from neuron_sim.sensors.observation.observation_window.reference import observation_window as reference
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected, dtype):
    reference = np.asarray(expected, np.float64)
    assert actual.shape == reference.shape and actual.dtype == dtype
    error = np.abs(actual.astype(np.float64) - reference)
    bound = 16 * np.finfo(dtype).eps * (np.abs(reference) + 1)
    assert np.all(error <= bound), (actual, reference)


def verify(result, dtype, duration, integral, square):
    duration = np.asarray(duration, np.float64)
    valid = duration > 0
    divisor = np.where(valid, duration, 1)
    np.testing.assert_array_equal(result.valid, valid, strict=True)
    check(result.duration, duration, dtype)
    check(result.integral, integral, dtype)
    check(result.square_integral, square, dtype)
    check(result.mean, integral / divisor, dtype)
    check(result.rms, np.sqrt(square / divisor), dtype)
    for field in result[:-1]:
        assert np.all(field[~valid] == 0)


def query(dtype, times, values, start, end, **kwargs):
    ring = np.asarray(values, dtype).reshape(1, len(times), -1)
    return observation_window(
        ring, np.array([0]), np.array([len(times)]), np.array([times], dtype),
        np.array([start], dtype), np.array([end], dtype), **kwargs
    )


@pytest.mark.parametrize('start,end,span', [
    (-10, 12, 8), (-1, 3, 3), (2.5, 12, 5.5), (0.25, 2, 1.75), (3, 3, 0),
    (5, 1, 0), (-3, 0, 0), (8, 10, 0), (12, 15, 0),
])
def test_constant_window(dtype, start, end, span):
    values = np.array([[-3, 0, 1.5]])
    result = query(dtype, [0, 0.25, 2, 8], np.repeat(values, 4, axis=0), start, end)
    verify(result, dtype, np.full((1, 3), span), span * values, span * values**2)


@pytest.mark.parametrize('start,end', [(0, 9), (0.5, 7), (2, 3.75), (1, 4), (0.125, 1.25)])
def test_irregular_ramp(dtype, start, end):
    times = np.array([0, 0.25, 1, 4, 9], dtype)
    result = query(dtype, times, 2 * times - 5, start, end)

    def primitive(time):
        return np.array([time**2 - 5 * time, (2 * time - 5)**3 / 6])

    integral, square = primitive(end) - primitive(start)
    verify(result, dtype, [[end - start]], [[integral]], [[square]])


def test_piecewise_clipped(dtype):
    result = query(dtype, [0, 1, 4, 6], [-1, 1, -2, 0], 0.5, 5)
    verify(result, dtype, [[4.5]], [[0.25 - 1.5 - 1.5]], [[1 / 6 + 3 + 7 / 3]])


@pytest.mark.parametrize('gap', ['mask', 'nan', 'timestamp', 'inf'])
def test_disjoint_coverage(dtype, gap):
    times = [0, 2, 3, 7, 10]
    values = [2, 2, 999, -4, -4]
    present = np.ones((1, 5), bool)
    if gap == 'mask':
        present[0, 2] = False
    elif gap == 'timestamp':
        times[2] = np.nan
    else:
        values[2] = float(gap)
    with np.errstate(all='raise'):
        result = query(dtype, times, values, 1, 9, present=present)
    verify(result, dtype, [[3]], [[-6]], [[36]])


def test_channel_gaps_across_wrap(dtype):
    times = np.array([[4, 8, 0, 1]], dtype)
    ring = np.array([[[4, 3, 9], [8, 3, np.nan], [0, 3, np.nan], [1, np.nan, 9]]], dtype)
    present = np.ones_like(ring, bool)
    present[0, 0, [0, 2]] = False
    result = observation_window(ring, np.array([2]), np.array([4]), times,
                                np.array([0], dtype), np.array([8], dtype), present=present)
    verify(result, dtype, [[1, 4, 0]], [[0.5, 12, 0]], [[1 / 3, 36, 0]])


@pytest.mark.parametrize('capacity,length', [(1, 1), (4, 0), (4, 1), (4, 2), (4, 3)])
def test_partial_ring(dtype, capacity, length):
    times = np.array([[5, 1, 2, 4]], dtype)[:, :capacity]
    ring = np.ones((1, capacity, 1), dtype)
    result = observation_window(ring, np.array([1 % capacity]), np.array([length]), times,
                                np.array([0], dtype), np.array([6], dtype))
    span = [[(0, 0, 1, 3)[length]]]
    verify(result, dtype, span, span, span)


def test_duplicate_time_break(dtype):
    with np.errstate(all='raise'):
        result = query(dtype, [0, 1, 1, 4], [2, 2, -1, -1], 0, 4)
    verify(result, dtype, [[4]], [[-1]], [[7]])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_history_resets_and_row_windows(dtype, nenv):
    rows = np.arange(nenv)
    state = np.zeros((nenv, 4, 2), dtype), np.zeros(nenv, int), np.zeros(nenv, int)
    for step, time in enumerate([0, 1, 2, 4, 5, 8, 9, 10, 12, 16, 19]):
        frame = np.column_stack((rows * 0 + time, rows + time)).astype(dtype)
        reset = rows[1::3] if step == 8 else rows[2::3] if step == 10 else ()
        state = observation_history(frame, *state, (), reset_ids=reset)[:3]
    history, cursor, length = state
    start = (9 + rows % 5).astype(dtype)
    end = (18 - rows % 2).astype(dtype)
    args = history[..., 1:], cursor, length, history[..., 0], start, end
    for array in args:
        array.flags.writeable = False
    reset_ids = rows[6::7]
    result = observation_window(*args, reset_ids=reset_ids)
    earliest = np.choose(rows % 3, [10, 12, 19])
    low = np.maximum(start, earliest).astype(np.float64)
    high = np.maximum(end, low)
    high[reset_ids] = low[reset_ids]
    integral = ((high + rows)**2 - (low + rows)**2) / 2
    square = ((high + rows)**3 - (low + rows)**3) / 3
    verify(result, dtype, (high - low)[:, None], integral[:, None], square[:, None])


@pytest.fixture(params=['nki', 'trn2'])
def evaluate(request, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.observation_window import kernel as window
    launches = []
    if request.param == 'trn2':
        from tests.support import compiled

        compile_neff = compiled._compile_bir_to_neff

        def with_stats(graph, options, inputs):
            flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
            return compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)

        monkeypatch.setattr(compiled, '_compile_bir_to_neff', with_stats)

    simulate = _conv.Kernel.simulate_batch

    def launch(kernel, *inputs):
        assert kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            outputs = simulate(kernel, *inputs)
        else:
            folder = tmp_path / str(len(launches))
            folder.mkdir()
            neff, outputs = compiled.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
        for name, output in zip(window.BINDING.writes, outputs, strict=True):
            assert output.shape == (128, 1, inputs[0].shape[2], 1)
            assert output.dtype == (np.int32 if name == 'valid' else np.float32)
        assert np.isin(outputs[-1], [0, 1]).all()
        launches.append(kernel)
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    models = {}

    def check(*args, **kwargs):
        expected = reference(*args, **kwargs)
        layout, data = window.prepare(*args, **kwargs)
        model = models.setdefault(layout, layout)
        count = len(launches)
        actual, info = _conv.run_segment(model, data, window.BINDING.segment)
        assert info['executed'] == 'simulator'
        assert len(launches) - count == (data.nenv + 127) // 128
        assert all(kernel is launches[0] for kernel in launches)
        np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
        for name in window.BINDING.writes[:-1]:
            value = getattr(actual, name)
            target = getattr(expected, name)
            assert value.shape == target.shape and value.dtype == target.dtype == np.float32
            np.testing.assert_array_equal(value[~expected.valid], 0.)
            ratio = np.abs(value.astype(np.float64) - target) / (16 * np.finfo(np.float32).eps *
                                                               (np.abs(target.astype(np.float64)) + 1))
            assert np.all(ratio <= 1), (name, ratio.max())
        return actual

    return check


def frame(times, values, start, end, cursor=0, length=None):
    capacity = len(times)
    ring = np.asarray(values, np.float32).reshape(1, capacity, -1)
    return (np.roll(ring, cursor, axis=1), np.array([cursor]), np.array([capacity if length is None else length]),
            np.roll(np.array([times], np.float32), cursor, axis=1), np.array([start], np.float32),
            np.array([end], np.float32))


@pytest.mark.simulator
@pytest.mark.compiled
def test_weighted_ramp(evaluate):
    args = frame([0, 1, 2, 10], [0, 1, 2, 10], 0, 10)
    result = evaluate(*args)
    assert abs(result.mean.item() - 5.) <= 16 * np.finfo(np.float32).eps * 6
    assert abs(result.mean.item() - args[0].mean()) > 1


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('start,end', [(-4, 9), (.5, 5), (1, 4), (2, 3), (6, 9), (-2, 0), (2, 2), (4, 1)])
def test_clipping(evaluate, start, end):
    evaluate(*frame([0, 1, 4, 6], [-1, 1, -2, 0], start, end, cursor=2))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('cause', ['slot', 'channel', 'nan', 'inf', 'timestamp', 'duplicate', 'backward'])
def test_disconnected(evaluate, cause):
    args = frame([0, 2, 3, 7, 10], [[2, 0], [2, 0], [99, 0], [-4, 0], [-4, 0]], 1, 9)
    ring, _, _, times, _, _ = args
    present = None
    if cause == 'slot':
        present = np.array([[True, True, False, True, True]])
    elif cause == 'channel':
        present = np.ones_like(ring, bool)
        present[0, 2, 0] = False
    elif cause in ('nan', 'inf'):
        ring[0, 2, 0] = np.nan if cause == 'nan' else -np.inf
    else:
        times[0, 2] = {'timestamp': np.inf, 'duplicate': 2, 'backward': 1}[cause]
    evaluate(*args, present=present)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('capacity,length', [(1, 1), (4, 0), (4, 1), (4, 2), (4, 3)])
def test_partial(evaluate, capacity, length):
    evaluate(*frame([0, 2, 4, 9][:capacity], [4, 3, 2, 1][:capacity], -1, 10, 1 % capacity, length))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dynamic(evaluate, nenv):
    rows = np.arange(nenv)
    times = np.array([0., .25, 1., 3., 8., 11.], np.float32)
    rng = np.random.default_rng(138)
    values = rng.uniform(-2, 2, (nenv, len(times), 3)).astype(np.float32)
    for step in range(2):
        cursor = (rows + 3 * step) % len(times)
        length = len(times) - (rows + step) % 4
        slots = (np.arange(len(times)) - cursor[:, None]) % len(times)
        ring = values[rows[:, None], slots]
        start = (.125 + rows % 3 + step).astype(np.float32)
        end = (10.5 - rows % 2 - 2 * step).astype(np.float32)
        present = np.ones_like(ring, bool)
        present[rows, (cursor + 3) % len(times), 1] = False
        args = ring, cursor, length, times[slots], start, end
        for array in (*args, present):
            array.flags.writeable = False
        evaluate(*args, present=present, reset_ids=rows[3 + step::5])
