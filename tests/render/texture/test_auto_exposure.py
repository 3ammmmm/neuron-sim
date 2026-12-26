"""Run identical per-camera sequences through NKI and lowered trn2 programs, then scalar rank and temporal references for linear auto exposure."""

import math
from itertools import count
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.texture.auto_exposure.reference import adapt
from neuron_sim.render.texture.auto_exposure.reference import adapt as reference
from neuron_sim.render.texture.display_transform.reference import display_transform
from tests.support import compiled
from tests.support.chip_probe import resources

BOUND = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)])
def run(request, tmp_path):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.texture.auto_exposure import kernel

    launches = count()

    def launch(rgb, valid, history, **settings):
        if request.param == 'level1':
            return kernel.adapt(rgb, valid, history, **settings)
        spec, data = kernel.bind(rgb, valid, history, **settings)
        leaf = kernel.build(spec)
        compile_trn2 = compiled.namespace()['compile_trn2']
        batches = []
        for inputs in leaf.batches(data):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(leaf.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
            assert report['instructions']['DMA'] <= leaf.instructions['DMA']
            assert tuple(out.dtype for out in outputs) == (np.int32, np.float32, np.float32)
            batches.append(outputs)
        arrays = []
        for name, chunks in zip(leaf.writes, zip(*batches, strict=True), strict=True):
            field = getattr(data, name)
            arrays.append(np.concatenate(chunks)[:data.nenv].reshape(field.shape).astype(field.dtype, copy=False))
        return kernel.AutoExposure(*arrays)

    return launch


def check(run, rgb, valid, previous=None, *, prior=None, frame=0, **settings):
    actual = run(rgb, valid, previous, **settings)
    expected = reference(rgb, valid, previous if prior is None else prior, **settings)
    assert_array_equal(actual.histogram, expected.histogram, strict=True)
    for name in ('target', 'exposure'):
        value = getattr(actual, name)
        goal = getattr(expected, name)
        assert value.shape == goal.shape and value.dtype == np.float32
        assert np.isfinite(value).all()
        goal64 = goal.astype(np.float64)
        ratio = np.abs(value - goal64) / ((1 + np.abs(goal64)) * BOUND)
        env, camera = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1
        endpoints = (goal == settings.get('min_exposure', 1/64)) | (goal == settings.get('max_exposure', 64))
        assert_array_equal(value[endpoints], goal[endpoints])
    fresh = np.ones(valid.shape[:2], bool)
    if previous is not None:
        fresh = settings.get('reset', False) | ~np.isfinite(previous)
    assert_array_equal(actual.exposure[fresh], actual.target[fresh])
    empty = expected.histogram.sum(-1) == 0
    assert_array_equal(actual.exposure[empty], actual.target[empty])
    if previous is not None:
        held = ~fresh & (empty | (settings['dt'] == 0))
        bounded = np.clip(previous, settings.get('min_exposure', 1/64), settings.get('max_exposure', 64))
        assert_array_equal(actual.exposure[held], bounded[held])
    return actual, expected


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_sequence(run, nenv):
    rng = np.random.default_rng(157 + nenv)
    shape = (nenv, 3, 4, 11)
    widths = np.array([3, 8, 11])[:, None, None]
    previous = prior = None
    for frame, levels in enumerate(((1, .25, 4), (8, .125, .5), (.25, 2, 8))):
        rgb = rng.uniform(-.15, 1.8, (*shape, 3)).astype(np.float32)
        rgb *= np.array(levels, np.float32)[:, None, None, None]
        valid = (rng.random(shape) > .1 * (frame + 1)) & (np.arange(11) < widths)
        rgb[~valid] = 1e10
        if frame == 1:
            valid[::3, 2] = False
        reset = np.zeros(shape[:2], bool)
        reset[::2, frame] = True
        light = np.maximum(rgb[valid], 0) @ np.array([.2126, .7152, .0722], np.float32)
        edges = np.exp2(np.arange(-15.875, 16, .25, dtype=np.float32))
        near = np.any(abs(light[:, None] - edges) < BOUND * (1 + edges), axis=1)
        assert near.sum() <= .01 * light.size
        result, goal = check(run, rgb, valid, previous, prior=prior, frame=frame, reset=reset,
                             dt=(0., .125, .017)[frame], low=.17, high=.74, tau_bright=.125, tau_dark=2.)
        previous, prior = result.exposure, goal.exposure


@pytest.mark.parametrize('low,high', [(0., 1.), (.2, .9), (.31, .71), (.02, .98)])
def test_partial_bins(run, low, high):
    levels = np.repeat([0., .25, 1., 4., 2.**25], [2, 28, 40, 29, 1]).astype(np.float32)
    rgb = np.broadcast_to(levels[None, None, :, None], (1, 2, 100, 3)).copy()
    rgb[:, 1] *= .25
    valid = np.ones(rgb.shape[:-1], bool)
    valid[:, 1, 57:] = False
    result, _ = check(run, rgb, valid, dt=0., low=low, high=high)
    assert_array_equal(result.histogram[0, 0, [0, 57, 65, 73, 129]], [2, 28, 40, 29, 1])


def test_all_bins(run):
    levels = np.exp2(np.arange(-16.25, 16.25, .25, dtype=np.float32))
    levels[0] = 0
    rgb = np.broadcast_to(levels[None, None, :, None], (1, 1, 130, 3))
    result, _ = check(run, rgb, np.ones(rgb.shape[:-1], bool), dt=.5)
    assert_array_equal(result.histogram, 1)


def test_tie_up(run):
    rgb = np.ones((1, 1, 128, 3), np.float32)
    rgb[0, 0, 0] = np.exp2(np.float32(.125))
    result, _ = check(run, rgb, np.ones(rgb.shape[:-1], bool), dt=0., low=0., high=1.)
    assert_array_equal(result.histogram[0, 0, 65:67], [127, 1])


def test_channels(run):
    rgb = np.array([[[[1, -4, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1], [0, np.inf, 1],
                      [np.nan, 1, 1], [0, 0, -np.inf], [1e-20] * 3, [4, 4, 4]]]], np.float32)
    valid = np.ones(rgb.shape[:-1], bool)
    valid[..., -1] = False
    result, _ = check(run, rgb, valid, dt=.1)
    assert result.histogram.sum() == 5


@pytest.mark.parametrize('width', [0, 6])
def test_empty(run, width):
    rgb = np.full((2, 3, width, 3), np.nan, np.float32)
    old = np.array([[.5, 4, 2], [np.nan, -1, 100]], np.float32)
    reset = np.zeros(old.shape, bool)
    reset[0, 1] = True
    result, _ = check(run, rgb, np.ones(rgb.shape[:-1], bool), old, dt=1., reset=reset)
    assert_array_equal(result.exposure, [[.5, 1, 2], [1, 1/64, 64]])


def test_zero_time(run):
    old = np.array([[1, 2, 3], [4, np.inf, np.nan]], np.float32)
    reset = np.array([[False, True, False], [True, False, False]])
    check(run, np.ones((2, 3, 3), np.float32), np.ones(old.shape, bool), old, dt=0., reset=reset)


@pytest.mark.parametrize('elapsed', [1e-6, 2., 8.])
def test_extreme_adaptation(run, elapsed):
    rgb = np.zeros((7, 3, 5, 3), np.float32)
    rgb[:, 1] = np.finfo(np.float32).max
    rgb[:, 2] = 1e-20
    old = np.tile(np.array([.5, 64, 1], np.float32), (7, 1))
    result, _ = check(run, rgb, np.ones(rgb.shape[:-1], bool), old, dt=elapsed,
                      min_exposure=.125, max_exposure=32768.)
    assert result.target[0, 2] < result.target[0, 0]


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def scalar_frame(rgb, valid, previous=None, *, dt, reset=False, low=0.02, high=0.98,
                 min_exposure=1 / 64, max_exposure=64, tau_bright=0.25, tau_dark=1.0):
    shape = valid.shape[:2]
    histogram = np.zeros((*shape, 130), np.int64)
    target = np.empty(shape)
    exposure = np.empty(shape)
    for view in np.ndindex(shape):
        bins = []
        for pixel, active in zip(rgb[view].reshape(-1, 3), valid[view].reshape(-1), strict=True):
            if not active or not all(map(math.isfinite, pixel)):
                continue
            red, green, blue = (max(0, float(value)) for value in pixel)
            light = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            index = 0 if not light else min(129, max(1, 65 + math.floor(4 * math.log2(light) + 0.5)))
            histogram[view][index] += 1
            bins.append(index)
        bins.sort()
        selected = bins[math.floor(low * len(bins)):math.ceil(high * len(bins))]
        fresh = previous is None or np.broadcast_to(reset, shape)[view] or not math.isfinite(previous[view])
        old = 1.0 if fresh else float(previous[view])
        old = min(max_exposure, max(min_exposure, old))
        goal = old
        if selected:
            stops = sum((max(1, index) - 65) / 4 for index in selected)
            goal = 0.18 / 2 ** (stops / len(selected)) if selected[-1] else max_exposure
            goal = min(max_exposure, max(min_exposure, goal))
        target[view] = goal
        tau = tau_dark if goal > old else tau_bright
        decay = math.exp(-dt / tau)
        exposure[view] = goal if fresh else old * decay + goal * (1 - decay)
    return histogram, target, exposure


def reference_check(rgb, valid, previous=None, *, reference_history=None, **options):
    with np.errstate(all="raise"):
        result = adapt(rgb, valid, previous, **options)
    history = previous if reference_history is None else reference_history
    counts, goal, gain = scalar_frame(rgb, valid, history, **options)
    np.testing.assert_array_equal(result.histogram, counts, strict=True)
    for actual, expected in ((result.target, goal), (result.exposure, gain)):
        assert actual.shape == valid.shape[:2] and actual.dtype == rgb.dtype
        error = np.abs(actual.astype(np.float64) - expected) / (1 + np.abs(expected))
        maximum = error.max() / (16 * np.finfo(rgb.dtype).eps)
        assert maximum <= 1
    return result, gain


@pytest.mark.parametrize("count", [1, 7, 129])
def test_mixed_width(dtype, count):
    rng = np.random.default_rng(570)
    shape = (count, 3, 4, 11)
    rgb = rng.uniform(-0.25, 2, (*shape, 3)).astype(dtype)
    valid = rng.random(shape) > 0.15
    valid &= np.arange(11) < np.array([3, 8, 11])[:, None, None]
    rgb[~valid] = 1e8
    old = rng.uniform(0.05, 2, shape[:2]).astype(dtype)
    if dtype == np.float32:
        light = np.maximum(rgb[valid].astype(np.float64), 0) @ [0.2126, 0.7152, 0.0722]
        edges = 2 ** np.arange(-15.875, 16, 0.25)
        near = np.abs(light[:, None] - edges) < 16 * np.finfo(dtype).eps * (1 + edges)
        points = np.count_nonzero(near.any(axis=1))
        assert points <= 0.01 * light.size
    result, _ = reference_check(rgb, valid, old, dt=0.07, low=0.17, high=0.74)
    np.testing.assert_array_equal(result.histogram.sum(-1), valid.sum((-2, -1)))


def test_bright_dark_sequence(dtype):
    valid = np.ones((2, 2, 5), bool)
    old = reference = None
    for light, elapsed in [(0.25, 0), (8, 0.125), (8, 0.25), (1 / 32, 0.25), (1 / 16, 1), (4, 2)]:
        rgb = np.full((*valid.shape, 3), light, dtype)
        rgb[:, 1] = 1 / light
        result, reference = reference_check(rgb, valid, old, reference_history=reference, dt=elapsed,
                                            tau_bright=0.125, tau_dark=2)
        old = result.exposure


@pytest.mark.parametrize("low,high", [(0, 1), (0.2, 0.9), (0.31, 0.71), (0.4, 0.5)])
def test_rank_clipping(dtype, low, high):
    levels = np.array([0, 0, 0.25, 0.25, 0.25, 1, 1, 1, 4, 2**25], dtype)
    rgb = np.repeat(levels[None, None, :, None], 3, axis=-1)
    result, _ = reference_check(rgb, np.ones(rgb.shape[:-1], bool), dt=0, low=low, high=high)
    np.testing.assert_array_equal(result.histogram[0, 0, [0, 57, 65, 73, 129]], [2, 3, 3, 1, 1])
    np.testing.assert_array_equal(result.exposure, result.target)


def test_outlier_rejected(dtype):
    rgb = np.ones((1, 1, 100, 3), dtype)
    rgb[0, 0, -1] = 1e30
    result, _ = reference_check(rgb, np.ones(rgb.shape[:-1], bool), dt=0.1)
    np.testing.assert_array_equal(result.target, np.array([[0.18]], dtype))


def test_large_gain_drop(dtype):
    rgb = np.full((1, 1, 3), np.finfo(dtype).max, dtype)
    valid = np.ones((1, 1), bool)
    for elapsed in range(2, 9):
        result, _ = reference_check(rgb, valid, np.full((1, 1), 64, dtype), dt=elapsed)
        assert result.target.item() == 1 / 64


def test_channels_and_invalid(dtype):
    rgb = np.array([[[[1, -4, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1], [0, np.inf, 1],
                      [np.nan, 1, 1], [0, 0, -np.inf], [1e-20] * 3, [4, 4, 4]]]], dtype)
    valid = np.ones(rgb.shape[:-1], bool)
    valid[..., -1] = False
    result, _ = reference_check(rgb, valid, dt=0.1)
    assert result.histogram.sum() == 5
    assert result.histogram[0, 0, 0] == result.histogram[0, 0, 1] == 1


def test_black_and_bounds(dtype):
    rgb = np.zeros((1, 3, 1, 3), dtype)
    rgb[:, 1] = 1e20
    rgb[:, 2] = 1e-20
    result, _ = reference_check(rgb, np.ones(rgb.shape[:-1], bool), dt=0, min_exposure=0.125, max_exposure=32768)
    np.testing.assert_array_equal(result.exposure[0, :2], [32768, 0.125])
    assert result.exposure[0, 2] < 32768


@pytest.mark.parametrize("width", [0, 6])
def test_empty_views(dtype, width):
    rgb = np.full((2, 3, width, 3), np.nan, dtype)
    old = np.array([[0.5, 4, 2], [np.nan, -1, 100]], dtype)
    reset = np.zeros(old.shape, bool)
    reset[0, 1] = True
    result, _ = reference_check(rgb, np.ones(rgb.shape[:-1], bool), old, dt=1, reset=reset)
    np.testing.assert_array_equal(result.exposure, [[0.5, 1, 2], [1, 1 / 64, 64]])
    np.testing.assert_array_equal(result.target, result.exposure)
    assert not result.histogram.any()


def test_local_reset_and_zero_dt(dtype):
    rgb = np.ones((2, 3, 3), dtype)
    old = np.array([[1, 2, 3], [4, 5, np.inf]], dtype)
    reset = np.zeros(old.shape, bool)
    reset[1, 0] = True
    for array in (old, rgb, reset):
        array.flags.writeable = False
    valid = np.ones(old.shape, bool)
    result, _ = reference_check(rgb, valid, old, dt=0, reset=reset)
    np.testing.assert_array_equal(result.exposure, np.array([[1, 2, 3], [0.18, 5, 0.18]], dtype))
    display = display_transform(rgb, result.exposure, valid)
    np.testing.assert_array_equal(display.exposed[..., 0], result.exposure)


@pytest.mark.parametrize("options", [dict(low=0.98), dict(high=1.1), dict(tau_bright=0), dict(tau_dark=-1),
                                     dict(min_exposure=0), dict(max_exposure=np.inf), dict(reset=[True])])
def test_bad_settings(dtype, options):
    with pytest.raises(ValueError):
        adapt(np.ones((1, 1, 3), dtype), np.ones((1, 1), bool), dt=1, **options)
