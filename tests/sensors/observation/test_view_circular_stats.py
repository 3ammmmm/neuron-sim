"""Compare the same frame streams on NKI and the lowered trn2 program."""

import cmath
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sensors.observation.view_circular_stats import reference as numpy_ref
from neuron_sim.sensors.observation.view_circular_stats.reference import run
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected, scale=None):
    reference = np.asarray(expected, np.float64)
    assert actual.shape == reference.shape
    error = np.abs(actual.astype(np.float64) - reference)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (np.abs(reference) if scale is None else scale))
    ratio = np.max(error / bound, initial=0)
    assert ratio <= 1, ratio


@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_complex_vectors(dtype, nenv):
    rng = np.random.default_rng(430)
    periods = np.array([1, math.tau, 2.5, 24], dtype)
    groups = np.array([2, 1, 0, 2, 0, 1, 1, 0, 2])
    centers = rng.uniform(-0.5, 0.5, (nenv, 3))
    turns = centers[:, groups] + rng.uniform(-0.21, 0.21, (nenv, groups.size))
    samples = ((turns + rng.integers(-5, 6, turns.shape)) * periods[groups]).astype(dtype)
    weights = rng.uniform(0.1, 4, samples.shape).astype(dtype)
    mask = rng.random(samples.shape) > 0.25
    result = run(samples, groups, periods, weights=weights, mask=mask)
    shape = (nenv, len(periods))
    total, sine, cosine, mean, strength, abs_sin, abs_cos = np.zeros((7, *shape))
    relative = np.zeros_like(samples, dtype=float)
    for row, group in np.ndindex(shape):
        period = float(periods[group])
        channels = np.flatnonzero((groups == group) & mask[row])
        if not len(channels):
            continue
        vectors = [float(weights[row, col]) * cmath.rect(1, math.tau * (float(samples[row, col]) % period) / period)
                   for col in channels]
        vector = sum(vectors)
        total[row, group] = sum(float(weights[row, col]) for col in channels)
        sine[row, group], cosine[row, group] = vector.imag, vector.real
        abs_sin[row, group] = sum(abs(term.imag) for term in vectors)
        abs_cos[row, group] = sum(abs(term.real) for term in vectors)
        mean[row, group] = cmath.phase(vector) * period / math.tau
        strength[row, group] = abs(vector) / total[row, group]
        for col, term in zip(channels, vectors, strict=True):
            relative[row, col] = cmath.phase(term / vector) * period / math.tau
    for name, field in result._asdict().items():
        assert field.dtype == (np.bool_ if name.endswith("valid") else dtype)
    check(result.weight_sum, total)
    check(result.sin_sum, sine, abs_sin)
    check(result.cos_sum, cosine, abs_cos)
    check(result.mean, mean)
    check(result.concentration, strength)
    check(result.relative, relative)
    check(result.unwrapped, mean)
    np.testing.assert_array_equal(result.valid, total > 0)
    np.testing.assert_array_equal(result.history_valid, total > 0)
    np.testing.assert_array_equal(result.relative_valid, mask)


def test_cross_boundary_not_linear(dtype):
    result = run(np.array([[179, -179], [359, 1]], dtype), [0, 0], 360)
    np.testing.assert_array_equal(result.mean, [[180], [0]])
    check(result.concentration, [[math.cos(math.radians(1))]] * 2)
    np.testing.assert_array_equal(result.relative, [[-1, 1], [-1, 1]])


def test_whole_turns_and_weights(dtype):
    samples = np.array([[0, 2, -6, 0], [40, -22, 66, -72]], dtype)
    result = run(samples, [0, 0, 1, 1], [8, 24], weights=[3, 4, 4, 3])
    angle = math.atan2(4, 3) / math.tau
    check(result.mean, [[8 * angle, -24 * angle]] * 2)
    check(result.concentration, [[5 / 7, 5 / 7]] * 2)
    np.testing.assert_array_equal(result.sin_sum, [[4, -4]] * 2)
    np.testing.assert_array_equal(result.cos_sum, [[3, 3]] * 2)


def test_empty_and_cancelled(dtype):
    samples = np.array([[0, 4, 1, 3, 5, 7], [2, 2, 2, 2, 2, 2]], dtype)
    result = run(samples, [0, 0, 1, 1, 1, 1], [8, 8, 8], mask=np.isfinite(samples) & (samples != 2))
    np.testing.assert_array_equal(result.weight_sum, [[2, 4, 0], [0, 0, 0]])
    for field in result[1:]:
        assert not field.any()


def test_invalid_readings_are_local(dtype):
    samples = np.array([[np.nan, np.inf, 1, 2, 3, 4, 5, 6, -2]], dtype)
    with np.errstate(all="raise"):
        result = run(samples, [0] * 9, 8, weights=[1, 1, -1, 0, np.inf, np.nan, 1, 3, 1],
                     mask=[True] * 6 + [False, True, True])
    np.testing.assert_array_equal(result.relative_valid, [[False] * 7 + [True, True]])
    np.testing.assert_array_equal(result.weight_sum, [[4]])
    np.testing.assert_array_equal(result.mean, [[-2]])
    np.testing.assert_array_equal(result.concentration, [[1]])
    assert not result.relative.any()


def test_half_turn_ties(dtype):
    result = run(np.array([[-4, 0], [4, 0], [0, -4]], dtype), [0, 0], 8, weights=[2, 1],
                 unwrapped=np.array([[0], [8], [4]], dtype), history_valid=np.ones((3, 1), bool))
    np.testing.assert_array_equal(result.mean, [[4], [4], [0]])
    np.testing.assert_array_equal(result.relative, [[0, 4]] * 3)
    np.testing.assert_array_equal(result.unwrapped, [[4], [12], [8]])


def test_half_turn_from_every_degree(dtype):
    start = np.arange(-179, 181, dtype=dtype)[:, None]
    first = run(start, [0], 360)
    end = np.column_stack((start - 180, start + 180))
    second = run(end, [0, 0], 360, unwrapped=first.unwrapped, history_valid=first.history_valid)
    np.testing.assert_array_equal(second.unwrapped, start + 180)
    assert not second.relative.any()
    opposing = run(np.column_stack((start, start + 180)), [0, 0], 360, weights=[3, 1])
    np.testing.assert_array_equal(opposing.mean, start)
    np.testing.assert_array_equal(opposing.relative[:, 1], 180)


def test_non_axial_cancellation_and_residual(dtype):
    samples = np.array([[13, 193], [13, 193]], dtype)
    result = run(samples, [0, 0], 360, weights=[[1, 1], [3, 1]])
    np.testing.assert_array_equal(result.valid, [[False], [True]])
    check(result.mean, [[0], [13]])
    check(result.concentration, [[0], [0.5]])
    np.testing.assert_array_equal(result.relative_valid, [[False, False], [True, True]])


def test_history_gaps_and_selective_reset(dtype):
    previous = np.array([[11, -11], [11, -11], [11, -11]], dtype)
    known = np.ones_like(previous, bool)
    samples = np.array([[0, 4, 3], [-3, -3, np.nan], [-3, -3, 3]], dtype)
    for array in (previous, known, samples):
        array.flags.writeable = False
    first = run(samples, [0, 0, 1], [8, 8], unwrapped=previous, history_valid=known, reset_ids=[1])
    np.testing.assert_array_equal(first.valid, [[False, True], [True, False], [True, True]])
    np.testing.assert_array_equal(first.history_valid, [[True, True], [True, False], [True, True]])
    check(first.unwrapped, [[11, -13], [-3, 0], [13, -13]])
    second = run(np.array([[-3, 2], [-2, 2], [-2, np.nan]], dtype), [0, 1], [8, 8],
                 unwrapped=first.unwrapped, history_valid=first.history_valid)
    check(second.unwrapped, [[13, -14], [-2, 2], [14, -13]])
    assert second.history_valid.all()


def test_async_history_129(dtype):
    rows = np.arange(129)
    previous = np.column_stack((8 * rows + 3, -8 * rows - 3)).astype(dtype)
    known = np.column_stack((rows % 3 != 0, rows % 4 != 0))
    samples = np.tile(np.array([-3, 3], dtype), (129, 1))
    mask = np.column_stack((rows % 5 != 0, rows % 7 != 0))
    reset = rows[::8]
    result = run(samples, [0, 1], [8, 8], mask=mask, unwrapped=previous, history_valid=known, reset_ids=reset)
    expected = np.zeros_like(previous)
    history = np.zeros_like(known)
    for row, group in np.ndindex(previous.shape):
        retained = known[row, group] and row not in reset
        history[row, group] = retained or mask[row, group]
        if retained:
            expected[row, group] = previous[row, group] + (2 if group == 0 else -2) * int(mask[row, group])
        elif mask[row, group]:
            expected[row, group] = samples[row, group]
    np.testing.assert_array_equal(result.unwrapped, expected)
    np.testing.assert_array_equal(result.history_valid, history)
    np.testing.assert_array_equal(result.valid, mask)


def test_multiple_revolutions(dtype):
    state = {}
    for step in range(31):
        expected = np.array([[step, -step], [-step, step]])
        result = run((expected % [4, 8]).astype(dtype), [0, 1], [4, 8], **state)
        check(result.unwrapped, expected)
        state = dict(unwrapped=result.unwrapped, history_valid=result.history_valid)


def test_zero_channels(dtype):
    result = run(np.empty((7, 0), dtype), [], [1, 2])
    assert result.relative.shape == (7, 0)
    assert result.mean.shape == (7, 2)
    assert not any(field.any() for field in result)


@pytest.mark.parametrize("changes", [
    dict(periods=[0]), dict(periods=[-1]), dict(periods=[np.inf]), dict(periods=[np.nan]),
    dict(group_ids=[0, -1]), dict(group_ids=[0, 1]), dict(group_ids=[0.0, 0.0]), dict(group_ids=[0]),
    dict(reset_ids=[1]), dict(reset_ids=[-1]), dict(weights=[1]), dict(mask=[1, 0]),
    dict(unwrapped=np.zeros((1, 1))), dict(history_valid=np.ones((1, 1), bool)),
])
def test_bad_inputs(changes):
    arguments = dict(samples=np.ones((1, 2)), group_ids=[0, 0], periods=[8])
    with pytest.raises(ValueError):
        run(**(arguments | changes))


GROUPS = (0, 1, 0, 1, 0, 1)
CASES = ('boundary', 'weights', 'cancellation', 'invalid', 'ties', 'reset', 'trajectory', 'tail',
         'random', 'large', 'empty', 'scalar', 'threshold', 'masked', 'opposite', 'unknown')


def _compiled(kernel, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime.conv import CAPACITY

    compile_trn2 = compiled_support.namespace()['compile_trn2']

    def launch(*args):
        folder = tmp_path_factory.mktemp('circular')
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
        allocation, = (folder / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        function, = json.loads(allocation.read_text())['functions']
        counts = Counter(ins['engine'] for block in function['blocks'] for ins in block['instructions'])
        occupied = set()
        for entry in function['allocations']:
            for location in entry.get('memorylocations', ()):
                if location['type'] == 'SB' and not location.get('runtime_reserved'):
                    assert location['allocated'] and location['dims'][0] == 128
                    start = location['addr']
                    occupied.update(range(start, start + location['dims'][1]))
        assert counts['DMA'] == kernel.instructions['DMA']
        assert 0 < len(occupied) <= kernel.sbuf_peak <= CAPACITY
        for name, value in zip(kernel.writes, outputs, strict=True):
            if name.endswith('valid'):
                assert value.dtype == np.int32 and ((value == 0) | (value == 1)).all()
        return outputs

    return launch


@pytest.fixture(scope='module')
def programs(tmp_path_factory):
    from neuron_sim.sensors.observation.view_circular_stats import kernel as device

    cache = {}

    def run(samples, group_ids, periods, **kwargs):
        data = device.bind(samples, group_ids, periods, **kwargs)
        key = (group_ids, data.periods.shape[1])
        if key not in cache:
            kernel = device.build(group_ids=group_ids, ngroup=key[1])
            kernel.simulate_batch = _compiled(kernel, tmp_path_factory)
            cache[key] = kernel
        return device.unpack(cache[key].simulate(data), samples.shape[1])

    return run


def _frames(case):
    periods = [8, 24, 1]
    if case == 'boundary':
        yield [[179, 359, -179, 1, 0, 0]], [360, 360, 5], dict(mask=[True] * 4 + [False] * 2)
    elif case == 'weights':
        yield [[0, 0, 2, -6, 8, 24], [40, -72, -22, 66, -8, 0]], periods, dict(weights=[2, 1, 4, 4, 1, 2])
    elif case == 'cancellation':
        yield [[13, 1, 193, 5, 2, 0]] * 2, [360, 8, 1], dict(weights=[[1, 1, 1, 1, 0, 0], [3, 1, 1, 1, 0, 0]])
    elif case == 'invalid':
        yield [[np.nan, np.inf, 1, -2, 0, 3], [1, -np.inf, 3, 4, -3, 2]], periods, dict(
            weights=[[1, 1, np.inf, np.nan, -1, 2], [0, 1, 2, 4, 3, 1]], mask=[True] * 5 + [False])
    elif case == 'ties':
        yield [[-4, 0, 0, -12, 4, 0], [0, 12, 4, 0, 0, 12]], periods, dict(
            unwrapped=np.array([[8, 12, 5], [4, -24, 0]], np.float32), history_valid=np.ones((2, 3), bool))
    elif case == 'reset':
        yield [[-3, 0, -3, 12, -3, 0]] * 3, periods, dict(
            weights=[1, 1, 1, 1, 1, 0], reset_ids=[1], history_valid=np.ones((3, 3), bool),
            unwrapped=np.array([[11, -11, 2], [np.nan, 4, 3], [-11, 11, -3]], np.float32))
    elif case == 'trajectory':
        for step in range(10):
            yield [[step % 4, -step % 8] * 3, [-step % 4, step % 8] * 3], [4, 8, 1], dict(
                mask=[step != 3, step != 5] * 3, reset_ids=[1] if step == 6 else [])
    elif case == 'tail':
        rows = np.arange(129)
        yield np.tile([-3, 3] * 3, (129, 1)), [8, 8, 1], dict(
            unwrapped=np.column_stack((8 * rows + 3, -8 * rows - 3, rows)).astype(np.float32),
            history_valid=np.column_stack((rows % 3 != 0, rows % 4 != 0, rows % 2 == 0)),
            mask=np.tile(np.column_stack((rows % 5 != 0, rows % 7 != 0)), (1, 3)), reset_ids=rows[::8])
    elif case == 'random':
        rng = np.random.default_rng(143)
        periods = np.array([np.pi * 2, 2.7, 9], np.float32)
        center = rng.uniform(-.5, .5, (129, 2))[:, GROUPS]
        turns = center + rng.uniform(-.18, .18, center.shape) + rng.integers(-20, 21, center.shape)
        yield turns * periods[list(GROUPS)], periods, dict(weights=rng.uniform(.1, 4, turns.shape),
                                                          mask=rng.random(turns.shape) > .2)
    elif case == 'large':
        yield [[np.finfo(np.float32).max, -2.**98, 0, 0, 0, 0]], [7, 2.7, 1], dict(weights=[1, 1, 0, 0, 0, 0])
    elif case == 'empty':
        yield np.empty((7, 0)), periods, {}
    elif case == 'scalar':
        yield [[0, 1, -1, 0, -2, 2], [4, 5, 6, 7, 8, 9]], 8, {}
    elif case == 'threshold':
        yield [[0, 0, 4, 12, 0, 0]], periods, dict(weights=[1 + 2.**-20, 1 + 2.**-17, 1, 1, 0, 0])
    elif case == 'masked':
        yield np.ones((7, 6)), periods, dict(mask=np.zeros(6, bool), reset_ids=[0, 5],
                                            unwrapped=np.arange(21, dtype=np.float32).reshape(7, 3),
                                            history_valid=np.ones((7, 3), bool))
    elif case == 'opposite':
        yield [[-1, -5, 3, 7, 3, 7]], periods, dict(weights=[3, 3, 1, 1, 1, 1])
    elif case == 'unknown':
        yield [[1, 3, 1, 3, 1, 3]], periods, dict(unwrapped=np.full((1, 3), np.nan, np.float32),
                                                history_valid=np.zeros((1, 3), bool))
    else:
        raise ValueError(case)


def _check(actual, expected):
    peak = error = 0.
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        if want.dtype == bool or name == 'weight_sum':
            np.testing.assert_array_equal(got, want)
            continue
        diff = np.abs(got.astype(np.float64) - want)
        ratio = diff / (16 * np.finfo(np.float32).eps * (np.abs(want.astype(np.float64)) + 1))
        assert ratio.max(initial=0) <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        peak = max(peak, ratio.max(initial=0))
        error = max(error, diff.max(initial=0))
    for name in ('mean', 'concentration', 'unwrapped', 'relative'):
        off = ~(expected.relative_valid if name == 'relative' else expected.valid)
        np.testing.assert_array_equal(getattr(actual, name)[off], getattr(expected, name)[off])


def _stream(case, run):
    reference, history = {}, {}
    for values, periods, options in _frames(case):
        samples = np.asarray(values, np.float32)
        groups = (0,) * samples.shape[1] if np.ndim(periods) == 0 else GROUPS[:samples.shape[1]]
        expected = numpy_ref.run(samples, groups, periods, **options, **reference)
        actual = run(samples, groups, periods, **options, **history)
        _check(actual, expected)
        if case in ('ties', 'boundary', 'trajectory', 'tail', 'large', 'opposite', 'threshold'):
            for name in ('mean', 'relative', 'unwrapped'):
                np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
        reference = dict(unwrapped=expected.unwrapped, history_valid=expected.history_valid)
        history = dict(unwrapped=actual.unwrapped, history_valid=actual.history_valid)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    from neuron_sim.sensors.observation.view_circular_stats import kernel as device
    from tests.support import kernel_contract_checks as _testing

    def simulate(*args, **kwargs):
        with _testing.simulator_only():
            return device.run(*args, **kwargs)

    _stream(case, simulate)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, programs):
    _stream(case, programs)
