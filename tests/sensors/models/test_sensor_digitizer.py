"""Enumerated codebooks and hand-traced digital sensor transitions.

Exercise dynamic sensor frames, including feedback of device history.
Run the same digital sensor trajectories in trn2 compiler simulation.
"""

from itertools import count
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sensors.models.sensor_digitizer.reference import sensor_digitizer
from neuron_sim.sensors.models.sensor_digitizer.reference import sensor_digitizer as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def enumerate_frame(observation, history, bounds, levels, hysteresis, missing, reset):
    tables = [np.linspace(float(low), float(high), count) for (low, high), count in zip(bounds, levels, strict=True)]
    value = np.full_like(observation, np.nan)
    code = np.full(observation.shape, -1, np.int64)
    saturated = np.zeros_like(missing)
    absent = missing.copy()
    state = history.astype(np.int64)
    for env, channel in np.ndindex(observation.shape):
        if reset[env]:
            state[env, channel] = -1
        sample = float(observation[env, channel])
        if missing[env, channel] or not np.isfinite(sample):
            absent[env, channel] = True
            continue
        table = tables[channel]
        saturated[env, channel] = not table[0] <= sample <= table[-1]
        sample = min(max(sample, table[0]), table[-1])
        distances = [abs(entry - sample) for entry in table]
        best = max(index for index, distance in enumerate(distances) if distance == min(distances))
        old = state[env, channel]
        extra = float(hysteresis[channel]) * (table[1] - table[0])
        if old >= 0 and extra > 0 and distances[old] <= distances[best] + 2 * extra:
            best = old
        value[env, channel] = table[best]
        code[env, channel] = state[env, channel] = best
    return value, code, saturated, absent, state


def check_frame(*inputs):
    for array in inputs:
        array.flags.writeable = False
    expected = enumerate_frame(*inputs)
    result = sensor_digitizer(*inputs)
    for actual, target in zip(result, expected, strict=True):
        assert_array_equal(actual, target, strict=True)
    assert not np.shares_memory(result.code, result.next_history)
    return result


@pytest.mark.parametrize("margin", [0, 0.125, 0.375])
def test_every_previous_code(dtype, margin):
    samples = np.arange(-40, 41, dtype=dtype) / 16
    bounds = np.array([[-2, 2], [-2, 0], [0, 1]], dtype)
    levels = np.array([5, 3, 2])
    frame = np.repeat(samples[:, None], 3, axis=1)
    for old in range(-1, 5):
        history = np.tile(np.minimum(old, levels - 1), (len(frame), 1))
        check_frame(frame, history, bounds, levels, np.full(3, margin, dtype),
                    np.zeros_like(frame, bool), np.zeros(len(frame), bool))


@pytest.mark.parametrize(("samples", "codes"), [
    ([-3, -2, -1.5, -0.5, 0.5, 1.5, 2, 3], [0, 0, 1, 2, 3, 4, 4, 4]),
    ([2, 1.5, 1, 0.5, 0, -0.5, -1, -1.5, -2], [4, 4, 3, 3, 2, 2, 1, 1, 0]),
])
def test_staircase_and_ties(dtype, samples, codes):
    history = np.array([[-1]])
    for sample, code in zip(samples, codes, strict=True):
        result = sensor_digitizer(np.array([[sample]], dtype), history, [[-2, 2]], [5], [0], [[False]], [False])
        assert_array_equal(result.code, [[code]])
        assert_array_equal(result.value, [[code - 2]])
        assert_array_equal(result.saturated, [[abs(sample) > 2]])
        assert_array_equal(result.next_history, [[code]])
        history = result.next_history


def test_all_midpoints_with_eleven_intervals(dtype):
    frame = (np.arange(11, dtype=dtype) + 0.5)[:, None]
    result = check_frame(frame, np.full(frame.shape, -1), np.array([[0, 11]], dtype), np.array([12]),
                         np.zeros(1, dtype), np.zeros_like(frame, bool), np.zeros(len(frame), bool))
    assert_array_equal(result.code[:, 0], np.arange(1, 12))


def test_closed_hysteresis_and_jumps(dtype):
    samples = [0, 0.5, 0.75, 0.8125, 0.5, 0.25, 0.1875, 4, -3]
    history = np.array([[-1]])
    for sample, expected in zip(samples, [0, 0, 0, 1, 1, 1, 0, 4, 0], strict=True):
        result = sensor_digitizer(np.array([[sample]], dtype), history, [[0, 4]], [5], [0.25], [[False]], [False])
        assert_array_equal(result.code, [[expected]])
        assert_array_equal(result.next_history, [[expected]])
        history = result.next_history


def test_missing_then_resume(dtype):
    history = np.array([[0, 1, 0, -1]], np.int32)
    config = np.tile(np.array([0, 1], dtype), (4, 1)), np.full(4, 2), np.full(4, 0.25, dtype)
    frame = np.array([[99, np.nan, np.inf, -np.inf]], dtype)
    result = check_frame(frame, history, *config, np.array([[True, False, False, False]]), np.array([False]))
    assert_array_equal(result.next_history, history)
    resumed = check_frame(np.full_like(frame, 0.625), result.next_history, *config,
                          np.zeros_like(frame, bool), np.array([False]))
    assert_array_equal(resumed.code, [[0, 1, 0, 1]])


def test_partial_reset_and_tail(dtype):
    rows = np.arange(129)
    history = np.column_stack((rows % 2, rows % 5, rows % 3))
    config = (np.array([[0, 1], [-4, 4], [10, 11]], dtype), np.array([2, 5, 3]), np.array([0.25, 0.125, 0], dtype))
    for ids in ([0, 65, 128], [127], []):
        reset = np.isin(rows, ids)
        frame = np.column_stack((np.full(129, 0.625), rows % 13 - 6, 10 + (rows % 7) / 4)).astype(dtype)
        missing = np.zeros_like(frame, bool)
        missing[::2, 1] = True
        result = check_frame(frame, history, *config, missing, reset)
        if 128 in ids:
            assert_array_equal(result.next_history[[126, 128], :2], [[0, 1], [1, -1]])
        history = result.next_history


def test_fractional_steps_and_exact_endpoints(dtype):
    frame = np.array([[0, 1, 2, 3, 4, 5]], dtype)
    bounds = np.tile(np.array([-0.1, 5], dtype), (6, 1))
    frame[0, 0] = bounds[0, 0]
    result = sensor_digitizer(frame, np.full_like(frame, -1, int), bounds, [6] * 6, [0] * 6,
                              np.zeros_like(frame, bool), [False])
    assert_array_equal(result.code, [np.arange(6)])
    assert_array_equal(result.value[0, [0, -1]], bounds[0], strict=True)
    expected = np.linspace(*bounds[0].astype(np.float64), 6)
    if dtype == np.float32:
        ratio = abs(result.value[0].astype(float) - expected) / (16 * np.finfo(dtype).eps * (abs(expected) + 1))
        assert ratio.max() <= 1
    else:
        assert_array_equal(result.value[0], expected)


@pytest.mark.parametrize(("field", "invalid"), [
    ("observation", [[1]]), ("observation", [1.0]),
    ("history", [[-2]]), ("history", [[3]]), ("history", [[1.0]]), ("history", [0]),
    ("bounds", [[1, 1]]), ("bounds", [[1, -1]]), ("bounds", [[0, np.inf]]), ("bounds", [0, 1]),
    ("levels", [1]), ("levels", [3.5]), ("levels", [2, 2]), ("levels", [2**54]),
    ("hysteresis", [-0.1]), ("hysteresis", [0.5]), ("hysteresis", [np.nan]), ("hysteresis", 0),
    ("missing", [[1]]), ("missing", [False]), ("reset", [1]), ("reset", [[True]]),
])
def test_invalid_inputs(field, invalid):
    inputs = dict(observation=[[0.0]], history=[[0]], bounds=[[0, 1]], levels=[3],
                  hysteresis=[0], missing=[[False]], reset=[True])
    inputs[field] = invalid
    with pytest.raises(ValueError):
        sensor_digitizer(**inputs)


CASES = ('half', 'rise', 'fall', 'disabled', 'endpoints', 'saturation', 'nonfinite', 'mask', 'reset',
         'fractional', 'scaled_half', 'large_codes', 'permutation', 'tail', 'random', 'rebind', 'trajectory')


def frame(case):
    count = {'tail': 129, 'random': 255, 'permutation': 17, 'reset': 7, 'scaled_half': 11}.get(case, 1)
    bounds = np.tile(np.array([0, 4], np.float32), (6, 1))
    levels = np.full(6, 5, np.int32)
    margin = np.full(6, 0.25, np.float32)
    samples = np.full((count, 6), 0.625, np.float32)
    history = np.zeros_like(samples, np.int64)
    missing = np.zeros_like(samples, bool)
    reset = np.zeros(count, bool)
    if case in ('half', 'rise', 'fall', 'disabled'):
        point = np.float32({'rise': 0.75, 'fall': 0.25}.get(case, 0.5))
        samples[0] = [np.nextafter(point, np.float32(0)), point, np.nextafter(point, np.float32(1)), 1.5, 2.5, 3.5]
        history.fill({'half': -1, 'fall': 1}.get(case, 0))
        if case == 'disabled':
            margin.fill(0)
    elif case == 'endpoints':
        samples[0] = [-1e-6, 0, 1e-6, 3.999999, 4, 4.000001]
    elif case == 'saturation':
        samples[0] = [-1e20, 1e20, 5, -4, 3.8, 2.1]
    elif case == 'nonfinite':
        samples[0] = [np.nan, np.inf, -np.inf, -1, 3, 8]
        history[0] = [3, -1, 2, 4, 1, 0]
    elif case == 'mask':
        samples[0] = [99, 99, -3, -3, 2, 2]
        missing[:, ::2] = True
    elif case in ('reset', 'tail'):
        history[:, 1::2] = np.arange(count)[:, None] % 5
        missing[::2, 1::2] = True
        reset[[1, count - 1]] = True
    elif case in ('fractional', 'random', 'permutation'):
        rng = np.random.default_rng(155 + count)
        bounds[:] = [[-0.1, 5], [-11, -7], [3, 20], [-4, 2], [-1, 1], [0, 11]]
        levels[:] = [6, 2, 12, 23, 257, 12]
        margin[:] = [0, 0.2, 0.375, 0.12, 0.49, 0.001]
        samples[:] = bounds[:, 0] + rng.uniform(-0.2, 1.2, samples.shape) * np.diff(bounds).ravel()
        history[:] = rng.integers(-1, levels, samples.shape)
        missing[:] = rng.random(samples.shape) < 0.1
        reset[:] = rng.random(count) < 0.2
        if case == 'fractional':
            samples[0] = [5, -9, 7, -1, 0.75, 10.5]
    elif case == 'scaled_half':
        levels.fill(12)
        bounds[:, 0] = [-4, 1, -8, 0, -32, 32]
        spacing = np.array([0.125, 0.25, 0.5, 1, 2, 4], np.float32)
        bounds[:, 1] = bounds[:, 0] + 11 * spacing
        samples[:] = bounds[:, 0] + (np.arange(count, dtype=np.float32)[:, None] + 0.5) * spacing
        history.fill(-1)
    elif case == 'large_codes':
        levels.fill(2**23)
        bounds[:, 1] = 2**23 - 1
        samples[0] = [0.5, 4194304.5, 8388605.5, 8388606.5, 8388607, 8388608]
        history.fill(-1)
    return samples, history, bounds, levels, margin, missing, reset


def compare(actual, expected, levels):
    for field in ('code', 'saturated', 'missing', 'next_history'):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field), strict=True)
    assert actual.value.dtype == np.float32
    np.testing.assert_array_equal(np.isnan(actual.value), expected.missing)
    fixed = (expected.code == 0) | (expected.code == levels - 1)
    np.testing.assert_array_equal(actual.value[fixed].view(np.uint32), expected.value[fixed].view(np.uint32))
    valid = ~expected.missing
    target = expected.value[valid].astype(np.float64)
    ratio = np.abs(actual.value[valid] - target) / ((np.abs(target) + 1) * 16 * np.finfo(np.float32).eps)
    assert (ratio <= 1).all()


def exercise(case, kernel, launch):
    from neuron_sim.sensors.models.sensor_digitizer import kernel as device

    inputs = frame(case)

    def check(args):
        expected = reference(*args)
        for array in args:
            array.flags.writeable = False
        actual = device.run(kernel, *args, launch=launch)
        compare(actual, expected, args[3])
        return actual

    result = check(inputs)
    samples, history, bounds, levels, margin, missing, reset = inputs
    if case in ('mask', 'nonfinite', 'saturation', 'tail'):
        check((np.full_like(samples, 0.625), result.next_history, bounds, levels, margin,
               np.zeros_like(missing), np.zeros_like(reset)))
    elif case == 'permutation':
        order = [4, 2, 5, 0, 3, 1]
        permuted = check((samples[:, order], history[:, order], bounds[order], levels[order], margin[order],
                          missing[:, order], reset))
        for original, reordered in zip(result, permuted, strict=True):
            np.testing.assert_array_equal(original[:, order], reordered)
    elif case == 'rebind':
        new_bounds = bounds.copy()
        new_bounds[::3, 1] = 2
        new_levels = levels.copy()
        new_levels[1::3] = 9
        new_margin = margin.copy()
        new_margin[2::3] = 0
        changed = check((samples, history, new_bounds, new_levels, new_margin, missing, reset))
        np.testing.assert_array_equal(result.code, 0)
        np.testing.assert_array_equal(changed.code, 1)
        check(inputs)
    elif case == 'trajectory':
        for sample, code in ((0.75, 0), (0.8125, 1), (0.25, 1), (0.1875, 0), (7, 4), (3.375, 4), (3.125, 3)):
            result = check((np.full_like(samples, sample), result.next_history, bounds, levels, margin, missing, reset))
            np.testing.assert_array_equal(result.code, code)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_simulated(case):
    import nki

    from neuron_sim.sensors.models.sensor_digitizer import kernel as device

    kernel = device.build(6)
    with patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
        exercise(case, kernel, kernel.simulate_batch)
        simulate.assert_called_with(kernel.function)


@pytest.mark.simulator
@pytest.mark.parametrize(('index', 'bad'), [(1, 5), (3, 1), (4, 0.5)])
def test_invalid_even_on_reset(index, bad):
    from neuron_sim.sensors.models.sensor_digitizer import kernel as device

    args = frame('reset')
    args[index][-1] = bad
    with pytest.raises(ValueError):
        device.sensor_digitizer(*args)


@pytest.mark.simulator
def test_grouped_batches():
    from neuron_sim.sensors.models.sensor_digitizer import kernel as device

    kernel = device.build(6, G=2)
    exercise('tail', kernel, kernel.simulate_batch)


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.sensors.models.sensor_digitizer import kernel as device

    return device.build(6)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled(case, kernel, tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    from tests.support.compiled import compile_trn2

    batches = count()

    def launch(*args):
        folder = tmp_path / str(next(batches))
        folder.mkdir()
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        if folder.name != '0':
            assert (folder / 'module.mlir').read_bytes() == (tmp_path / '0' / 'module.mlir').read_bytes()
        assert len(outputs) == 5
        for index, array in enumerate(outputs):
            assert array.shape == (128, 1, 6, 1)
            assert array.dtype == (np.float32 if index == 0 else np.int32)
        for flags in outputs[2:4]:
            assert ((flags == 0) | (flags == 1)).all()
        return outputs

    exercise(case, kernel, launch)
