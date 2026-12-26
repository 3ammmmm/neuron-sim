"""Full frames and direct device-state handoff against the reference statistics."""

import math

import numpy as np
import pytest

from neuron_sim.sensors.observation.group_observation_stats.reference import run
from tests.support.chip_probe import resources
from tests.constraint.core.test_efc_jac import compile_program


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def empty(groups, channels, dtype):
    shape = (groups, channels)
    return np.zeros(shape, np.int64), np.zeros(shape, dtype), np.zeros(shape, dtype)


def check(actual, expected, dtype):
    reference = np.asarray(expected, np.float64)
    assert actual.shape == reference.shape and actual.dtype == dtype
    error = np.abs(actual.astype(np.float64) - reference)
    bound = 16 * np.finfo(dtype).eps * (np.abs(reference) + 1)
    assert np.all(error <= bound)


@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_stream_per_sample(dtype, nenv):
    rng = np.random.default_rng(650)
    state = empty(5, 4, dtype)
    count, mean, m2 = empty(5, 4, np.float64)
    for step, size in enumerate((nenv, 13, nenv, 5)):
        ids = (np.arange(size) + step) % 3
        ids[-1] = 3
        obs = rng.integers(-32, 33, (size, 4)).astype(dtype) / 8
        mask = rng.random(obs.shape) > [0.1, 0.4, 0.7, 1.0]
        mask[-1, :2] = True
        obs[~mask] = np.nan
        frozen = [step == 1, False, step == 2, False, True]
        reset = [1, 3] if step == 2 else []
        result = run(obs, ids, *state, mask=mask, frozen=frozen, reset_ids=reset)
        for group in reset:
            count[group] = mean[group] = m2[group] = 0
        for row, channel in zip(*np.nonzero(mask), strict=True):
            group = ids[row]
            if frozen[group]:
                continue
            key = group, channel
            value = float(obs[row, channel])
            count[key] += 1
            delta = value - mean[key]
            mean[key] += delta / count[key]
            m2[key] += delta * (value - mean[key])
        variance = m2 / np.maximum(count, 1)
        expected = np.zeros(obs.shape)
        for row, channel in zip(*np.nonzero(mask), strict=True):
            key = ids[row], channel
            expected[row, channel] = (float(obs[row, channel]) - mean[key]) / (math.sqrt(variance[key]) or 1)
        np.testing.assert_array_equal(result.count, count, strict=True)
        np.testing.assert_array_equal(result.valid, mask, strict=True)
        np.testing.assert_array_equal(result.bad, np.zeros(size, bool), strict=True)
        check(result.mean, mean, dtype)
        check(result.m2, m2, dtype)
        check(result.variance, variance, dtype)
        check(result.normalized, expected, dtype)
        state = result[:3]


def test_interleaved_group_isolation(dtype):
    obs = np.array([[104], [-5], [100], [1], [102]], dtype)
    result = run(obs, [1, 0, 1, 0, 1], *empty(3, 1, dtype))
    np.testing.assert_array_equal(result.count, [[2], [3], [0]])
    check(result.mean, [[-2], [102], [0]], dtype)
    check(result.m2, [[18], [8], [0]], dtype)
    check(result.variance, [[9], [8 / 3], [0]], dtype)
    peak = math.sqrt(1.5)
    check(result.normalized, [[peak], [-1], [-peak], [1], [0]], dtype)


def test_merge_and_frozen_clip(dtype):
    state = np.array([[9], [2]]), np.array([[0], [5]], dtype), np.array([[8], [8]], dtype)
    obs = np.array([[8], [10], [-10]], dtype)
    result = run(obs, [1, 0, 1], *state, frozen=[False, True], clip=2)
    np.testing.assert_array_equal(result.count, [[10], [2]])
    check(result.mean, [[1], [5]], dtype)
    check(result.m2, [[98], [8]], dtype)
    check(result.variance, [[9.8], [4]], dtype)
    check(result.normalized, [[1.5], [2], [-2]], dtype)


def test_reset_precedes_freeze_and_first_sample(dtype):
    state = np.full((4, 1), 2), np.full((4, 1), 5, dtype), np.full((4, 1), 8, dtype)
    obs = np.array([[7], [8], [9]], dtype)
    for field in (*state, obs):
        field.flags.writeable = False
    result = run(obs, [1, 0, 2], *state, reset_ids=[2, 1, 2], frozen=[True, True, False, False])
    np.testing.assert_array_equal(result.count, [[2], [0], [1], [2]])
    check(result.mean, [[5], [0], [9], [5]], dtype)
    check(result.m2, [[8], [0], [0], [8]], dtype)
    check(result.variance, [[4], [0], [0], [4]], dtype)
    check(result.normalized, [[7], [1.5], [0]], dtype)
    for old, new in zip(state, result[:3], strict=True):
        assert not np.shares_memory(old, new)


def test_missing_and_bad_rows(dtype):
    obs = np.array([[3, np.nan], [7, np.inf], [2, 4], [5, 6]], dtype)
    mask = np.array([[1, 0], [1, 1], [0, 1], [1, 0]], bool)
    result = run(obs, [1, 0, 0, 1], *empty(2, 2, dtype), mask=mask)
    np.testing.assert_array_equal(result.bad, [False, True, False, False])
    mask[1] = False
    np.testing.assert_array_equal(result.valid, mask)
    np.testing.assert_array_equal(result.count, [[0, 1], [2, 0]])
    check(result.mean, [[0, 4], [4, 0]], dtype)
    check(result.m2, [[0, 0], [2, 0]], dtype)
    check(result.normalized, [[-1, 0], [0, 0], [0, 0], [1, 0]], dtype)


def test_frozen_constant_row_mask(dtype):
    state = np.array([[3], [2]]), np.array([[5], [-4]], dtype), np.zeros((2, 1), dtype)
    obs = np.array([[-3], [np.inf], [2]], dtype)
    result = run(obs, [1, 1, 0], *state, frozen=[True, True], mask=[True, False, True])
    for old, new in zip(state, result[:3], strict=True):
        np.testing.assert_array_equal(old, new, strict=True)
    assert not result.bad.any()
    check(result.normalized, [[1], [0], [-3]], dtype)


@pytest.mark.parametrize("shape", [(0, 2), (3, 0), (5, 2)])
def test_no_readings(dtype, shape):
    size, channels = shape
    state = empty(2, channels, dtype)
    for field in state:
        field.fill(2)
    result = run(np.ones(shape, dtype), np.arange(size) % 2, *state, mask=np.zeros(size, bool), reset_ids=[1])
    for field in result[:3]:
        np.testing.assert_array_equal(field[0], 2)
        np.testing.assert_array_equal(field[1], 0)
    check(result.variance, np.array([[1] * channels, [0] * channels]), dtype)
    check(result.normalized, np.zeros(shape), dtype)
    assert not result.bad.any() and not result.valid.any()


@pytest.mark.parametrize("ids", [[-1], [2], [0.5], [True], [0, 1]])
def test_invalid_group(ids):
    with pytest.raises(ValueError):
        run(np.ones((1, 1)), ids, *empty(2, 1, np.float64))


@pytest.mark.parametrize("options", [{"reset_ids": [-1]}, {"frozen": [True]}, {"mask": [True, False]}])
def test_invalid_selection(options):
    with pytest.raises(ValueError):
        run(np.ones((1, 1)), [0], *empty(2, 1, np.float64), **options)


def _replicate(values):
    return np.broadcast_to(values, (128, 1, *values.shape)).copy()


def _launch(kernel, args, level, folder):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    for value, shape, dtype in zip(args, kernel.shapes, kernel.dtypes, strict=True):
        assert value.shape == shape and value.dtype == dtype
    if level == 'nki':
        with _testing.simulator_only():
            return kernel.simulate_batch(*args)
    folder.mkdir()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
        outputs, seconds, instructions = compile_program(kernel, args, folder)
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert report['instructions']['DMA'] == kernel.instructions['DMA']
    assert instructions['MATMUL'] and instructions['CROSS_LANE_REDUCE']
    return outputs


def _check(outputs, expected, lanes, history, reset, clip):
    for index, (name, actual, reference) in enumerate(zip(expected._fields, outputs, expected, strict=True)):
        if index < 4:
            target = _replicate(reference)
        else:
            rows = reference.reshape(len(reference), -1)
            target = np.pad(rows, ((0, 128 * lanes - len(rows)), (0, 0))).reshape(128, lanes, 1, -1)
        assert actual.shape == target.shape, name
        assert actual.dtype == (np.int32 if name in ('count', 'valid', 'bad') else np.float32), name
        if name in ('count', 'valid', 'bad'):
            np.testing.assert_array_equal(actual, target, err_msg=name)
        else:
            target = target.astype(np.float64)
            error = np.abs(actual - target)
            ratio = error / (16 * np.finfo(np.float32).eps * (np.abs(target) + 1))
            assert np.all(ratio <= 1), (name, ratio.max())
            if name in ('mean', 'm2'):
                unchanged = (outputs[0] == history[0]) & ~reset[None, None, :, None]
                np.testing.assert_array_equal(actual[unchanged], history[index][unchanged])
                np.testing.assert_array_equal(actual[outputs[0] == 0], 0.)
            if name == 'normalized':
                np.testing.assert_array_equal(actual[outputs[5] == 0], 0.)
                if clip is not None:
                    endpoints = np.abs(target) == clip
                    np.testing.assert_array_equal(actual[endpoints], target[endpoints])


def _stream(level, folder, nenv, groups, channels, case, clip):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.group_observation_stats import kernel as group_observation_stats
    lanes = (nenv + 127) // 128
    kernel = group_observation_stats.build(G=lanes, groups=groups, channels=channels, clip=clip)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    rng = np.random.default_rng(165 + nenv)
    shape = (groups, channels)
    count = np.arange(1, groups * channels + 1, dtype=np.int32).reshape(shape)
    if case in ('first', 'constant', 'cross'):
        count.fill(0)
    if case == 'large':
        count[0, 0] = 2**24 + 1
    state = count, (count % 5).astype(np.float32), (count % 7).astype(np.float32)
    history = tuple(map(_replicate, state))
    for step in range(2):
        obs = rng.integers(-48, 49, (nenv, channels)).astype(np.float32) / 8
        ids = (np.arange(nenv) + step) % max(groups - 1, 1)
        mask = np.ones_like(obs, bool)
        frozen = np.zeros(groups, bool)
        reset = np.zeros(groups, bool)
        if case == 'cross':
            ids[[0, 128]] = 0
            obs[128] = 12 + step
            mask[1:128, 0] = False
        elif case == 'missing':
            mask[:] = rng.random(obs.shape) > .3
            mask[:, -1] = False
            obs[~mask] = np.nan
            obs[1:3, 0] = [np.inf, -np.inf]
            obs[-1, 0] = np.nan
            mask[[1, 2, -1], 0] = True
        elif case == 'freeze':
            frozen[step] = True
            mask[::3, 1] = False
        elif case == 'clear' and step:
            reset[[0, 1, -1]] = True
            frozen[[0, 2]] = True
        elif case == 'constant':
            obs[:] = 1024.125
            mask[::2, -1] = False
        elif case == 'rows':
            mask[step::3] = False
        expected = run(obs, ids, *state, mask=mask[:, 0] if case == 'rows' else mask,
                       frozen=frozen, reset_ids=np.flatnonzero(reset), clip=clip)

        def frame(values):
            dtype = np.float32 if values.dtype == np.float32 else np.int32
            packed = np.zeros((128 * lanes, values.shape[-1]), dtype)
            packed[:nenv] = values
            return packed.reshape(128, lanes, 1, -1)

        args = (frame(obs), frame(ids[:, None]), *history, frame(mask),
                _replicate(frozen[:, None].astype(np.int32)), _replicate(reset[:, None].astype(np.int32)))
        outputs = _launch(kernel, args, level, folder / str(step))
        _check(outputs, expected, lanes, history, reset, clip)
        history = outputs[:3]
        state = expected[:3]


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv,groups,channels,case,clip', [
    (1, 1, 1, 'first', None), (7, 4, 3, 'freeze', 1.5), (129, 4, 3, 'cross', None),
    (129, 5, 4, 'missing', None), (7, 4, 2, 'clear', 2.), (129, 3, 2, 'constant', None),
    (257, 3, 2, 'rows', 0.), (7, 3, 2, 'large', None), (41, 1, 2, 'constant', None),
])
def test_stream(level, tmp_path, nenv, groups, channels, case, clip):
    _stream(level, tmp_path, nenv, groups, channels, case, clip)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_wrong_group_count(level, tmp_path, monkeypatch):
    from neuron_sim.sensors.observation.group_observation_stats import kernel as group_observation_stats
    original = group_observation_stats._group

    def wrong(cx, group, inputs, outputs, ones, priority):
        if group == 0:
            inputs = (*inputs[:2], inputs[2].rows(1, 1), *inputs[3:])
        original(cx, group, inputs, outputs, ones, priority)

    monkeypatch.setattr(group_observation_stats, '_group', wrong)
    with pytest.raises(AssertionError, match='count'):
        _stream(level, tmp_path, 7, 4, 3, 'freeze', 1.5)
