import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sensors.observation.observation_stats.reference import observation_stats
from neuron_sim.sensors.observation.observation_stats.reference import observation_stats as reference
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def empty(width, dtype):
    return np.zeros(width, np.int64), np.zeros(width, dtype), np.zeros(width, dtype)


def check(actual, expected, dtype):
    assert actual.dtype == dtype
    reference = np.asarray(expected, np.float64)
    assert actual.shape == reference.shape
    error = np.abs(actual.astype(np.float64) - reference)
    assert np.all(error <= 16 * np.finfo(dtype).eps * (np.abs(reference) + 1))


@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_stream_against_offline_and_sample_updates(dtype, nenv):
    rng = np.random.default_rng(204)
    state = empty(4, dtype)
    history = [[] for _ in range(4)]
    running = np.zeros(4)
    squares = np.zeros(4)
    for size in (nenv, 3, 11):
        obs = rng.normal(size=(size, 4)).astype(dtype)
        obs[:, 2] = 0.1
        mask = rng.random(obs.shape) > [0.1, 0.6, 0.2, 0.8]
        mask[-1] = True
        result = observation_stats(obs, *state, mask=mask)
        np.testing.assert_array_equal(result.valid, mask)
        assert not result.bad.any()
        for row, channel in zip(*np.nonzero(mask), strict=True):
            value = float(obs[row, channel])
            samples = history[channel]
            samples.append(value)
            diff = value - running[channel]
            running[channel] += diff / len(samples)
            squares[channel] += diff * (value - running[channel])

        counts = [len(samples) for samples in history]
        means = [math.fsum(samples) / len(samples) for samples in history]
        moments = [math.fsum((value - avg)**2 for value in samples)
                   for samples, avg in zip(history, means, strict=True)]
        variance = np.divide(moments, counts)
        expected = np.zeros(obs.shape)
        for row, channel in zip(*np.nonzero(mask), strict=True):
            scale = math.sqrt(variance[channel]) or 1.0
            expected[row, channel] = (float(obs[row, channel]) - means[channel]) / scale
        np.testing.assert_array_equal(result.count, counts, strict=True)
        check(result.mean, running, dtype)
        check(result.m2, squares, dtype)
        check(result.mean, means, dtype)
        check(result.m2, moments, dtype)
        check(result.variance, variance, dtype)
        check(result.normalized, expected, dtype)
        state = result.count, result.mean, result.m2


def test_old_sample_weight(dtype):
    obs = np.array([[10, 0]], dtype)
    result = observation_stats(obs, np.array([9, 1]), np.array([0, 10], dtype), np.array([8, 0], dtype))
    np.testing.assert_array_equal(result.count, [10, 2])
    check(result.mean, [1, 5], dtype)
    check(result.m2, [98, 50], dtype)
    check(result.variance, [9.8, 25], dtype)
    check(result.normalized, [[9 / math.sqrt(9.8), -1]], dtype)


def test_eval_saved_constant_and_unseen(dtype):
    state = np.array([2, 4, 0]), np.array([1, 7, 0], dtype), np.array([8, 0, 0], dtype)
    obs = np.array([[6, 8, -9], [-3, 7, 4]], dtype)
    for field in (*state, obs):
        field.flags.writeable = False
    result = observation_stats(obs, *state, update=False)
    for saved, returned in zip(state, result[:3], strict=True):
        np.testing.assert_array_equal(saved, returned, strict=True)
        assert not np.shares_memory(saved, returned)
    check(result.variance, [4, 0, 0], dtype)
    check(result.normalized, [[2.5, 1, -9], [-2, 0, 4]], dtype)


def test_clip_after_merge(dtype):
    obs = np.array([[-6], [0], [6]], dtype)
    result = observation_stats(obs, *empty(1, dtype), clip=0.75)
    check(result.m2, [72], dtype)
    check(result.normalized, [[-0.75], [0], [0.75]], dtype)


@pytest.mark.parametrize("nenv", [0, 7])
def test_no_samples(dtype, nenv):
    state = np.array([4, 0]), np.array([5, 0], dtype), np.array([12, 0], dtype)
    obs = np.full((nenv, 2), np.nan, dtype)
    result = observation_stats(obs, *state, mask=np.zeros(nenv, bool))
    for saved, returned in zip(state, result[:3], strict=True):
        np.testing.assert_array_equal(saved, returned, strict=True)
    assert not result.valid.any() and not result.bad.any()
    check(result.variance, [3, 0], dtype)
    np.testing.assert_array_equal(result.normalized, np.zeros_like(obs), strict=True)


@pytest.mark.parametrize("update", [True, False])
def test_bad_rows_and_masked_nonfinite(dtype, update):
    obs = np.array([[1, np.nan], [3, 7], [np.inf, 90], [-80, -np.inf], [5, np.nan]], dtype)
    mask = np.ones_like(obs, bool)
    mask[-1, 1] = False
    with np.errstate(all="raise"):
        result = observation_stats(obs, *empty(2, dtype), mask=mask, update=update)
    np.testing.assert_array_equal(result.bad, [True, False, True, True, False], strict=True)
    np.testing.assert_array_equal(result.valid, [[0, 0], [1, 1], [0, 0], [0, 0], [1, 0]])
    np.testing.assert_array_equal(result.count, [2, 1] if update else [0, 0])
    check(result.mean, [4, 7] if update else [0, 0], dtype)
    check(result.m2, [2, 0] if update else [0, 0], dtype)
    expected = np.zeros(obs.shape)
    expected[1] = [-1, 0] if update else [3, 7]
    expected[-1, 0] = 1 if update else 5
    check(result.normalized, expected, dtype)


def test_tail_and_inactive_channel(dtype):
    obs = np.full((129, 2), 10000, dtype)
    obs[[0, 128], 0] = [9999, 10001]
    mask = np.zeros(obs.shape, bool)
    mask[[0, 128], 0] = True
    state = np.array([0, 2]), np.array([0, 3], dtype), np.array([0, 8], dtype)
    for field in (*state, obs, mask):
        field.flags.writeable = False
    result = observation_stats(obs, *state, mask=mask)
    np.testing.assert_array_equal(result.count, [2, 2])
    check(result.mean, [10000, 3], dtype)
    check(result.m2, [2, 8], dtype)
    expected = np.zeros_like(obs)
    expected[[0, 128], 0] = [-1, 1]
    np.testing.assert_array_equal(result.normalized, expected, strict=True)


def test_row_mask(dtype):
    obs = np.array([[1, 4], [np.nan, 100], [3, 8]], dtype)
    result = observation_stats(obs, *empty(2, dtype), mask=[True, False, True])
    assert not result.bad.any()
    check(result.normalized, [[-1, -1], [0, 0], [1, 1]], dtype)


@pytest.mark.parametrize("kwargs", [{"clip": -1}, {"clip": np.inf}, {"mask": [1]}, {"mask": [True, False]}])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        observation_stats(np.ones((1, 2)), *empty(2, np.float64), **kwargs)


def test_count_overflow():
    with pytest.raises(OverflowError):
        observation_stats(np.ones((1, 1)), np.array([255], np.uint8), np.zeros(1), np.zeros(1))


@pytest.fixture(params=['nki', 'trn2'])
def launch(request, tmp_path):
    import nki
    from neuron_sim.runtime import conv as _conv
    if request.param == 'trn2':
        compiler = compiled.fresh()
    calls = []

    def run(kernel, *args):
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        assert tuple(arg.shape for arg in args) == kernel.shapes
        assert tuple(arg.dtype for arg in args) == kernel.dtypes
        calls.append(kernel.segment)
        if request.param == 'nki':
            actual = nki.simulate(kernel.function)(*args)
        else:
            folder = str(tmp_path / str(len(calls)))
            neff, actual = compiler.compile_trn2(kernel.function, *args, artifacts_dir=folder, simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
        for flag in actual[-2:]:
            assert flag.dtype == np.int32 and ((flag == 0) | (flag == 1)).all()
        assert not actual[-2][args[1] == 0].any()
        np.testing.assert_array_equal(actual[-3][actual[-2] == 0], 0.)
        assert not actual[-1][~args[1].any(axis=2)].any()
        return actual

    yield run
    assert calls and set(calls) == {'observation_stats'}


def _check(launch, obs, history=None, **options):
    from neuron_sim.sensors.observation.observation_stats.kernel import observation_stats
    obs = np.asarray(obs, np.float32)
    width = obs.shape[1]
    if history is None:
        state = np.zeros(width, np.int64), np.zeros(width, np.float32), np.zeros(width, np.float32)
        history = state, state
    saved, expected_state = history
    for array in (obs, *saved):
        array.flags.writeable = False
    expected = reference(obs, *expected_state, **options)
    got = observation_stats(obs, *saved, launch=launch, **options)
    assert got._fields == expected._fields
    for name, actual, target in zip(expected._fields, got, expected, strict=True):
        assert actual.shape == target.shape and actual.dtype == target.dtype
        if target.dtype != np.float32:
            np.testing.assert_array_equal(actual, target, strict=True)
        else:
            error = abs(actual.astype(np.float64) - target)
            bound = 16 * np.finfo(np.float32).eps * (1. + abs(target.astype(np.float64)))
            ratio = (error / bound).max(initial=0.)
            assert ratio <= 1., name
    np.testing.assert_array_equal(got.normalized[~expected.valid], 0.)
    frozen = expected.count == expected_state[0]
    for actual, previous in zip(got[:3], saved, strict=True):
        assert not np.shares_memory(actual, previous)
        assert actual[frozen].tobytes() == previous[frozen].tobytes()
    return got[:3], expected[:3]


@pytest.mark.simulator
@pytest.mark.compiled
def test_single_history(launch):
    state = np.array([9, 1]), np.array([0, 10], 'f'), np.array([8, 0], 'f')
    saved, _ = _check(launch, [[10, 0]], (state, state))
    np.testing.assert_allclose(saved[2], [98., 50.], rtol=0, atol=0)


@pytest.mark.simulator
@pytest.mark.compiled
def test_tail(launch):
    obs = np.full((129, 3), 10000., 'f')
    obs[[0, 128], 0] = [9999, 10001]
    obs[-1, 1] = -2
    mask = np.zeros(obs.shape, bool)
    mask[[0, 128], 0] = True
    mask[:, 1] = True
    _check(launch, obs, mask=mask)


@pytest.mark.simulator
@pytest.mark.compiled
def test_empty(launch):
    state = np.array([5, 0]), np.array([-2, 0], 'f'), np.array([16, 0], 'f')
    _check(launch, np.empty((0, 2), 'f'), (state, state))


@pytest.mark.simulator
@pytest.mark.compiled
def test_all_masked(launch):
    _check(launch, np.full((7, 3), np.nan), mask=np.zeros(7, bool))


@pytest.mark.simulator
@pytest.mark.compiled
def test_constant(launch):
    _check(launch, np.tile([.1, -37., 0.], (257, 1)))


@pytest.mark.simulator
@pytest.mark.compiled
def test_continuous(launch):
    rng = np.random.default_rng(120)
    history = None
    for size, shift in ((7, -5), (129, 3), (13, 1)):
        obs = rng.normal(shift, 2., (size, 4))
        mask = rng.random(obs.shape) > [.1, .5, .2, .8]
        history = _check(launch, obs, history, mask=mask)


@pytest.mark.simulator
@pytest.mark.compiled
def test_eval_freeze(launch):
    state = np.array([2, 4, 0]), np.array([1, 7, 0], 'f'), np.array([8, 0, 0], 'f')
    _check(launch, [[6, 8, -9], [-3, 7, 4], [1, np.inf, 1]], (state, state), update=False)


@pytest.mark.simulator
@pytest.mark.compiled
def test_bad_rows(launch):
    obs = np.arange(131 * 3, dtype='f').reshape(-1, 3)
    obs[[0, 127, 128, 129], [1, 0, 2, 1]] = [np.nan, np.inf, -np.inf, np.nan]
    mask = np.ones_like(obs, bool)
    mask[129, 1] = False
    _check(launch, obs, mask=mask)


@pytest.mark.simulator
@pytest.mark.compiled
def test_row_clip(launch):
    _check(launch, [[-6], [0], [99], [6]], mask=np.array([True, True, False, True]), clip=.75)


@pytest.mark.simulator
@pytest.mark.compiled
def test_exact_large_count(launch):
    state = np.array([2**24 + 1, 7], np.int32), np.array([1, 2], 'f'), np.array([8, 1], 'f')
    _check(launch, [[2, 3], [1, 4]], (state, state), mask=np.array([[True, False], [True, False]]))


@pytest.mark.simulator
@pytest.mark.compiled
def test_channel_boundary(launch):
    obs = np.random.default_rng(41).normal(size=(7, 129)).astype('f')
    obs[2, -1] = np.inf
    _check(launch, obs)


@pytest.mark.simulator
@pytest.mark.compiled
def test_cross_block_bad_row(launch):
    obs = np.zeros((130, 129), 'f')
    mask = np.zeros_like(obs, bool)
    mask[0, [0, 128]] = True
    mask[127:130, [0, 128]] = True
    obs[127:, 0] = [2, 100, 4]
    obs[127:, 128] = [6, np.inf, np.nan]
    mask[129, 128] = False
    (count, mean, m2), _ = _check(launch, obs, mask=mask)
    np.testing.assert_array_equal(count[[0, 128]], [3, 2])
    np.testing.assert_array_equal(mean[[0, 128]], [2, 3])
    np.testing.assert_array_equal(m2[[0, 128]], [8, 18])


@pytest.mark.simulator
@pytest.mark.compiled
def test_full_block(launch):
    obs = np.random.default_rng(18).normal(size=(128, 5)).astype('f')
    _check(launch, obs)


@pytest.mark.simulator
@pytest.mark.compiled
def test_late_first_valid(launch):
    obs = np.full((259, 3), np.nan, 'f')
    obs[128:131, 0] = [1.e6, 1.e6 + .25, 1.e6 - .25]
    obs[256:, 1] = [-3, 2, 10]
    obs[258, 2] = .1
    _check(launch, obs, mask=np.isfinite(obs))


@pytest.mark.simulator
@pytest.mark.compiled
def test_zero_clip(launch):
    _check(launch, [[-3, 1], [0, 2], [11, 8]], clip=0.)


@pytest.mark.simulator
@pytest.mark.compiled
def test_frozen_large_frame(launch):
    state = np.array([1, 0, 80]), np.array([2, 0, 10], 'f'), np.array([0, 0, 40], 'f')
    obs = np.random.default_rng(39).normal(size=(130, 3)).astype('f')
    _check(launch, obs, (state, state), update=False, clip=1.5)


@pytest.mark.simulator
@pytest.mark.compiled
def test_counter_overflow(launch):
    from neuron_sim.sensors.observation.observation_stats.kernel import observation_stats
    obs = np.ones((2, 1), 'f')
    state = np.array([254], np.uint8), np.ones(1, 'f'), np.zeros(1, 'f')
    with pytest.raises(OverflowError):
        reference(obs, *state)
    with pytest.raises(OverflowError):
        observation_stats(obs, *state, launch=launch)


@pytest.mark.simulator
@pytest.mark.compiled
def test_partial_history(launch):
    state = np.array([33, 0, 5]), np.array([-1, 0, 7], 'f'), np.array([8, 0, 0], 'f')
    obs = np.array([[9, -1, 3], [-1, 4, 0], [5, -2, 0]], 'f')
    mask = np.array([[True, False, False], [True, True, False], [True, True, False]])
    _check(launch, obs, (state, state), mask=mask)
