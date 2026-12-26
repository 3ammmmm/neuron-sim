"""Independent quarter-tick integration and order statistics for the windowed quantile view.

Check physical NKI and trn2 results against the independent float32 ring view.
"""

from dataclasses import replace
from math import ceil
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sensors.observation.view_window_quantiles.reference import view_window_quantiles
from neuron_sim.sensors.observation.view_window_quantiles.reference import view_window_quantiles as reference
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _history(dtype, values, times, now, window):
    size = len(times)
    return dict(
        ring=np.array(values, dtype=dtype).reshape(1, size, -1),
        cursor=np.array([0]), length=np.array([size]),
        timestamps=np.array([times], dtype=dtype),
        episode=np.zeros((1, size), dtype=int), current_episode=np.array([0]),
        now=np.array([now], dtype=dtype), window=np.array([window], dtype=dtype),
        levels=[1, 0.5, 0, 0.25, 0.75, 0.5],
    )


def _reference(ring, cursor, length, timestamps, episode, current_episode, now, window, levels,
               present=None, threshold=3):
    nenv, capacity, width = ring.shape
    quantiles = np.zeros((nenv, len(levels), width), dtype=ring.dtype)
    median = np.zeros((nenv, width), dtype=ring.dtype)
    mad = np.zeros_like(median)
    coverage = np.zeros_like(median)
    outlier = np.zeros_like(median, dtype=bool)
    for row in range(nenv):
        frames = []
        for age in range(length[row]):
            slot = (int(cursor[row]) - age - 1) % capacity
            stamp = float(timestamps[row, slot])
            if episode[row, slot] == current_episode[row] and np.isfinite(stamp):
                frames.append((stamp, -age, slot))

        def sample(at, channel, frames=frames, row=row):
            frame = max((item for item in frames if item[0] <= at), default=None)
            if frame is None:
                return None
            slot = frame[2]
            if present is not None and not np.broadcast_to(present[row, slot], (width,))[channel]:
                return None
            value = float(ring[row, slot, channel])
            return value if np.isfinite(value) else None

        for channel in range(width):
            end = float(now[row])
            ticks = int(window[row] * 4)
            readings = [sample(end - (tick + 0.5) / 4, channel) for tick in reversed(range(ticks))]
            ordered = sorted(value for value in readings if value is not None)
            count = len(ordered)
            if not count:
                continue
            coverage[row, channel] = count / 4
            for index, level in enumerate(levels):
                quantiles[row, index, channel] = ordered[max(0, ceil(level * count) - 1)]
            middle = (count - 1) // 2
            center = ordered[middle]
            spread = sorted(abs(value - center) for value in ordered)[middle]
            median[row, channel] = center
            mad[row, channel] = spread
            latest = sample(end, channel)
            outlier[row, channel] = latest is not None and abs(latest - center) > threshold * spread
    return quantiles, median, mad, coverage, coverage > 0, outlier


def _reference_check(inputs):
    expected = _reference(**inputs)
    for array in inputs.values():
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    result = view_window_quantiles(**inputs)
    for actual, wanted in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, wanted, strict=True)
    return result


def test_unequal_duration(dtype):
    result = _reference_check(_history(dtype, [80, 1, 2, 3], [-8, 7, 8, 9], 10, 10))
    assert result.quantiles.ravel().tolist() == [80, 80, 1, 3, 80, 80]
    assert result.median.item() == 80 and result.mad.item() == 0
    assert result.outlier.item()


def test_weighted_mad_changes_decision(dtype):
    inputs = _history(dtype, [-10, -1, 0, 3, 20], [0, 1, 2, 6, 9], 10, 10)
    inputs["threshold"] = 7
    result = _reference_check(inputs)
    assert result.median.item() == 0 and result.mad.item() == 1
    assert result.outlier.item()


@pytest.mark.parametrize("window", [0, 0.5, 3.25, 6, 18])
def test_clip_both_ends(dtype, window):
    _reference_check(_history(dtype, [4, 1, 4, 7, 99], [-3, 0, 2.25, 5, 6.25], 6, window))


@pytest.mark.parametrize("latest,flag", [(7, False), (8, True), (-6, True), (1, False)])
def test_strict_mad_boundary(dtype, latest, flag):
    inputs = _history(dtype, [3, 1, -1, 3, 1, latest], [0, 2, 3, 4, 5, 7], 7, 7)
    inputs["levels"] = [0.25, 1]
    result = _reference_check(inputs)
    assert result.median.item() == 1 and result.mad.item() == 2
    assert result.outlier.item() is flag


def test_time_tie_after_wrap_and_episode_restart(dtype):
    inputs = _history(dtype, [5, 9, 200, 300, 1, 6], [2, 4, 3, 0, 0, 2], 5, 12)
    inputs["cursor"][:] = 2
    inputs["length"][:] = 5
    inputs["episode"][0, 3] = 1
    result = _reference_check(inputs)
    assert result.quantiles.ravel().tolist() == [9, 5, 1, 1, 5, 5]
    assert result.coverage.item() == 5


def test_equal_values_stable_and_lower_median(dtype):
    result = _reference_check(_history(dtype, [-0.0, 0.0, 5], [0, 1, 2], 4, 4))
    assert np.signbit(result.quantiles[0, 3, 0])
    assert not np.signbit(result.median.item())
    assert result.median.item() == 0


def test_gaps_and_bad_readings(dtype):
    inputs = _history(dtype, [[1, 2], [4, np.nan], [90, 3], [8, np.inf]], [0, 1, np.nan, 4], 5, 5)
    inputs["present"] = np.array([[True, False, True, True]])
    result = _reference_check(inputs)
    assert result.coverage.tolist() == [[2, 1]]
    assert result.outlier.tolist() == [[True, False]]


@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_independent_windows(dtype, nenv):
    rng = np.random.default_rng(4501)
    capacity = 13
    shape = (nenv, capacity)
    ring = rng.integers(-12, 13, (*shape, 4)).astype(dtype) / 4
    present = rng.random(ring.shape) > 0.18
    present[:, :, 2] = False
    ring[~present] = 999
    ring[:, 3, 0] = np.nan
    length = rng.integers(0, capacity + 1, nenv)
    length[-1] = capacity
    inputs = dict(
        ring=ring, cursor=rng.integers(0, capacity, nenv), length=length,
        timestamps=rng.integers(-20, 30, shape).astype(dtype) / 4,
        episode=rng.integers(0, 2, shape), current_episode=rng.integers(0, 2, nenv),
        now=rng.integers(9, 29, nenv).astype(dtype) / 4,
        window=rng.integers(4, 42, nenv).astype(dtype) / 4,
        levels=[0.875, 0, 0.375, 1, 0.125], present=present, threshold=1.5,
    )
    result = _reference_check(inputs)
    if nenv == 129:
        assert result.valid[-1].any() and result.outlier.any()


@pytest.mark.parametrize("field,value", [
    ("levels", [-0.1]), ("levels", [np.nan]), ("levels", [1.1]), ("threshold", -1),
    ("length", np.array([3])), ("present", np.ones((1, 2))), ("window", np.array([-1.])),
])
def test_invalid(field, value):
    inputs = _history(np.float64, [1, 2], [0, 1], 3, 3)
    inputs[field] = value
    with pytest.raises(ValueError):
        view_window_quantiles(**inputs)


CASES = ('unequal', 'stable', 'empty', 'switch', 'wrapped', 'restart', 'missing', 'boundary', 'tail')


def _case(case):
    nenv = {'tail': 129, 'switch': 7, 'restart': 7}.get(case, 1)
    times = np.tile(np.array([-3, 1, 2, 6, 9, 10], 'f'), (nenv, 1))
    ring = np.tile(np.array([[-10, 8], [-1, 3], [0, 3], [3, 4], [20, 5], [8, 9]], 'f'), (nenv, 1, 1))
    current = np.arange(nenv, dtype=np.int64) + 2**50
    args = dict(ring=ring, timestamps=times, now=np.full(nenv, 10, 'f'), window=np.full(nenv, 10, 'f'),
                episode=np.repeat(current[:, None], 6, axis=1), current_episode=current,
                cursor=np.zeros(nenv, int), length=np.full(nenv, 6), levels=[1, .5, 0, .25, .75, .5])
    if case == 'unequal':
        args['threshold'] = 7
    elif case == 'stable':
        times[0] = [1, 0, 2, 4, 5, 7]
        ring[0, :, 0] = [0., -0., 5, 5, 5, 9]
        args['now'][:] = 4
    elif case == 'empty':
        args['length'][:] = 0
        args['levels'] = []
    elif case == 'switch':
        args['window'][:] = [0, .25, 1, 4, 5.25, 8, 21]
        args['levels'] = [.95, 0, .01, 1]
    elif case == 'wrapped':
        args['cursor'][:] = 2
        args['length'][:] = 5
        times[0] = [6, 9, 8, 0, 2, 6]
        args['present'] = np.array([[True, True, True, False, True, True]])
    elif case == 'restart':
        for index in range(nenv):
            args['episode'][index, :index] += 1 << (16 * (index % 4))
        args['episode'][1, -1] -= 1
    elif case == 'missing':
        times[0, :3] = [np.inf, np.nan, -np.inf]
        ring[0, 4] = [np.nan, -np.inf]
        args['present'] = np.ones_like(ring, bool)
        args['present'][0, 5, 0] = False
        args['present'][0, 3, 1] = False
    elif case == 'boundary':
        times[0] = [0, 2, 3, 4, 5, 7]
        ring[0] = [[3, 3], [1, 1], [-1, -1], [3, 3], [1, 1], [7, 8]]
        args['now'][:] = 7
    elif case == 'tail':
        rng = np.random.default_rng(145)
        ring[:-1] = rng.integers(-20, 21, ring[:-1].shape) / 4
        times[:-1] = rng.uniform(-4, 12, times[:-1].shape)
        args['window'][:-1] = rng.uniform(0, 15, nenv - 1)
        args['cursor'][:-1] = rng.integers(0, 6, nenv - 1)
        args['length'][:-1] = rng.integers(0, 7, nenv - 1)
        args['present'] = rng.random(ring.shape) > .15
        args['present'][-1] = True
        ring[-1] += 100
    return args


def _kernel_check(actual, expected, levels):
    from neuron_sim.sensors.observation.view_window_quantiles import kernel as view
    for name, result, target in zip(view.BINDING.writes, actual, expected, strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype
        if target.dtype == bool:
            np.testing.assert_array_equal(result, target, err_msg=name)
            continue
        error = np.abs(result.astype('d') - target)
        ratio = error / (16 * np.finfo('f').eps * (np.abs(target.astype('d')) + 1))
        assert ratio.max(initial=0) <= 1, name
        np.testing.assert_array_equal(np.signbit(result[target == 0]), np.signbit(target[target == 0]))
        invalid = ~expected.valid
        if name == 'quantiles':
            endpoints = np.isin(levels, [0, 1])
            np.testing.assert_array_equal(result[:, endpoints], target[:, endpoints])
            invalid = np.broadcast_to(invalid[:, None], target.shape)
        np.testing.assert_array_equal(result[invalid], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    from neuron_sim.sensors.observation.view_window_quantiles import kernel as view
    from tests.support.kernel_contract_checks import simulator_only
    args = _case(case)
    expected = reference(**args)
    with simulator_only():
        actual = view.view_window_quantiles(**args)
    _kernel_check(actual, expected, args['levels'])
    if case == 'unequal':
        assert actual.median[0, 0] == 0 and actual.mad[0, 0] == 1 and actual.outlier[0, 0]
    elif case == 'boundary':
        assert actual.outlier.tolist() == [[False, True]]
    elif case == 'stable':
        assert np.signbit(actual.quantiles[0, 3, 0]) and not np.signbit(actual.median[0, 0])
    elif case == 'tail':
        assert actual.outlier[-1].any() and actual.median[-1, 0] == 100


@pytest.mark.simulator
def test_nki_reuse():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.view_window_quantiles import kernel as view
    from tests.support.kernel_contract_checks import simulator_only
    args = _case('switch')
    model, data = view.prepare(**args)
    for shift in (0, 2):
        args['window'] = np.roll(args['window'], shift)
        with simulator_only():
            result, info = _conv.run_segment(model, data.replace(window=args['window']), view.BINDING.segment)
        assert info['executed'] == 'simulator'
        _kernel_check(view.unpack(model, result), reference(**args), args['levels'])
    assert len(model._kernels) == 1


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, monkeypatch, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.view_window_quantiles import kernel as view
    from tests.support import compiled

    compile_neff = compiled._compile_bir_to_neff

    def with_stats(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)

    monkeypatch.setattr(compiled, '_compile_bir_to_neff', with_stats)
    args = _case(case)
    expected = reference(**args)
    model, data = view.prepare(**args)
    kernel = view.build(model)
    batches = 0
    for batch, inputs in enumerate(kernel.batches(data)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        path, outputs = compiled.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(path).stat().st_size > 0
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert kernel.sbuf_peak <= _conv.CAPACITY
        rows = batch * 128 + np.arange(128)
        rows[rows >= data.nenv] = 0
        fields = {}
        for name, output in zip(kernel.writes, outputs, strict=True):
            host = getattr(data, name)
            assert output.shape == (128, 1, model.width, max(1, model.queries) if name == 'quantiles' else 1)
            if host.dtype == bool:
                assert output.dtype == np.int32 and ((output == 0) | (output == 1)).all()
            else:
                assert output.dtype == np.float32
            fields[name] = output.reshape(128, *host.shape[1:]).astype(host.dtype, copy=False)
        actual = view.unpack(model, view.WindowQuantiles(**fields))
        _kernel_check(actual, view.WindowQuantiles(*(field[rows] for field in expected)), args['levels'])
        batches += 1
    assert batches == (data.nenv + 127) // 128
