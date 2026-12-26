"""Run the same runtime sequence cases through NKI and trn2 BIR simulation."""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.texture.texture_sequence.reference import sample_texture_sequence
from tests.chip.contact.test_broadphase import segment_resources
from tests.support import compiled as compiled_support


def scene(case):
    times = np.array([0, .375, 1.75, 2.25], np.float32)
    display = np.array([-7, -.25, 0, .375, 1.25, 2.25, 3.25], np.float32)
    settings = dict(period=3.5, loop=True)
    if case == 'seam':
        delta = np.spacing(np.float32(3.5))
        display = np.array([-3.5, -.125, 2.25, 3, 3.5 - delta, 3.5, 3.5 + delta], np.float32)
    elif case == 'reverse':
        settings.update(rate=-1.5, offset=.375)
    elif case == 'long':
        display = np.array([2.**45, -2.**100, 2.**127, -2.**33, 2.**69, 2.**96, -2.**124], np.float32)
    elif case == 'clamp':
        settings.update(loop=False)
    elif case == 'single':
        times = times[:1]
        display = display[-1:]
    elif case == 'tail':
        env = np.arange(129)
        display = ((env * 29 % 137 - 52) / 8).astype(np.float32)
        settings.update(rate=np.resize([-1.5, 0., .5, 2., -1.], env.size), offset=(env % 9) / 4, loop=env % 3 != 1)
        display[-1] = 1.375
    elif case == 'bad':
        display[:3] = [np.nan, np.inf, -np.inf]
    elif case == 'pause':
        times[1:3] = [.2, 1.1]
        settings.update(period=3.1, rate=0, offset=[-1.2, 0, .2, 1.1, 2.25, 3.1, 6.3])
    rng = np.random.default_rng(580 + len(display))
    shape = (times.size, 3, 5)
    rgb = rng.random((*shape, 3), dtype=np.float32)
    alpha = rng.random(shape, dtype=np.float32)
    normal = rng.random((*shape, 3), dtype=np.float32)
    if case in ('single', 'pause'):
        normal = rng.integers(0, 256, normal.shape, dtype=np.uint8)
        rgb = rng.integers(0, 256, rgb.shape, dtype=np.uint8)
    if case == 'single':
        alpha = rng.integers(0, 256, alpha.shape, dtype=np.uint8)
    layers = np.ones(times.size, bool)
    if case == 'missing':
        layers[1] = False
        rgb[1] = np.nan
    if case == 'missing_first':
        layers[0] = False
        normal[0] = np.nan
    uv = rng.uniform(-.5, 1.5, (display.size, 2, 2, 2)).astype(np.float32)
    uv[:, 0] = [[0, 1], [.31, .57]]
    mask = np.ones(uv.shape[:-1], bool)
    mask[:, 1, 1] = False
    if case == 'bad':
        uv[3, 0, 1, 0] = np.inf
        uv[4, 1, 0, 1] = np.nan
    return (times, rgb, alpha, normal, layers, display, uv, mask), settings


def compiled(kernel, inputs, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled_support.namespace()
    folder.mkdir()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
        neff, result = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    assert compiler['instruction_counts'](folder)['GATHER'] >= 8
    report = segment_resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    return result


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['seam', 'reverse', 'long', 'clamp', 'single', 'missing', 'missing_first',
                                  'bad', 'pause', 'tail'])
def test_sequence(level, case, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.texture.texture_sequence import kernel as texture_sequence

    args, settings = scene(case)
    expected = sample_texture_sequence(*args, **settings)
    spec, data = texture_sequence.bind(*args, **settings)
    kernel = texture_sequence.build(spec)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    outputs = []
    for index, batch in enumerate(kernel.batches(data)):
        with np.errstate(invalid='ignore', over='ignore'):
            outputs.append(kernel.simulate_batch(*batch) if level == 'nki' else
                           compiled(kernel, batch, tmp_path / str(index)))
    assert len(outputs) == (data.nenv + 127) // 128
    for name, reference, parts in zip(expected._fields, expected, zip(*outputs, strict=True), strict=True):
        actual = np.concatenate(parts)[:data.nenv].reshape(reference.shape)
        if name in ('frames', 'valid'):
            np.testing.assert_array_equal(actual, reference.astype(np.int32), strict=True)
            continue
        assert actual.dtype == reference.dtype == np.float32
        np.testing.assert_array_equal(actual[~expected.valid], 0.)
        if name == 'weight':
            np.testing.assert_array_equal(actual[reference == 0], 0.)
        else:
            keys = expected.weight == 0
            np.testing.assert_array_equal(actual[:, 0, 0][keys[:, 0, 0]], reference[:, 0, 0][keys[:, 0, 0]])
        error = np.abs(actual.astype(np.float64) - reference)
        ratio = error / (1 + np.abs(reference.astype(np.float64))) / (16 * np.finfo(np.float32).eps)
        assert ratio.max() <= 1


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def gradient(frame, col, row):
    tag = (frame + 1) ** 2
    return np.stack((tag + col, 2 * frame + row, col * row + 3 * row,
                     24 - tag + col - row, 2 * col + frame, 16 - row - frame, tag + row + col), axis=-1) / 32


def layers(dtype, count=4):
    frame, row, col = np.indices((count, 3, 5))
    data = gradient(frame, col, row).astype(dtype)
    return data[..., :3], data[..., 3], data[..., 4:], np.ones(count, bool)


def traverse(times, local, loop, period):
    if loop:
        local -= math.floor(local / period) * period
    for index, start in enumerate(times):
        if local <= start:
            return index, index, 0.
        if index + 1 < len(times):
            end = times[index + 1]
        elif loop and index:
            end = period
        else:
            return index, index, 0.
        if local < end:
            return index, (index + 1) % len(times), (local - start) / (end - start)


def check_float(actual, expected, dtype):
    assert actual.dtype == dtype
    error = np.max(np.abs(actual.astype(np.float64) - expected) / (1 + np.abs(expected)))
    assert error <= 16 * np.finfo(dtype).eps


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_gradient_playback(dtype, nenv):
    times = np.array([0, .375, 1.75, 2.25], dtype)
    env = np.arange(nenv)
    display = ((env * 29 % 137 - 52) / 8).astype(dtype)
    rate = np.resize(np.array([-1.5, 0, .5, 2, -1], dtype), nenv)
    offset = ((env % 9) / 4).astype(dtype)
    loop = env % 3 != 1
    uv = np.array([[[-1, 2], [.31, .57]], [[.8, .25], [.52, .72]]], dtype)
    uv = np.broadcast_to(uv, (nenv, 2, 2, 2)).copy()
    uv[:, 1, 0, 0] = (env % 17) / 16
    valid = np.ones(uv.shape[:-1], bool)
    maps = layers(dtype)
    for shift in (0, .625):
        display += shift
        result = sample_texture_sequence(times, *maps, display, uv, valid, period=3.5,
                                         rate=rate, offset=offset, loop=loop)
        pairs = np.empty((*valid.shape, 2), np.intp)
        weights = np.empty(valid.shape)
        expected = np.empty((*valid.shape, 7))
        for index in env:
            local = float(display[index]) * float(rate[index]) + float(offset[index])
            first, second, weight = traverse(times.tolist(), local, loop[index], 3.5)
            pairs[index] = first, second
            weights[index] = weight
            col, row = np.moveaxis(uv[index].astype(float), -1, 0)
            col, row = np.clip(col * 5 - .5, 0, 4), np.clip(row * 3 - .5, 0, 2)
            expected[index] = (1 - weight) * gradient(first, col, row) + weight * gradient(second, col, row)
        np.testing.assert_array_equal(result.frames, pairs, strict=True)
        np.testing.assert_array_equal(result.valid, valid, strict=True)
        check_float(result.weight, weights, dtype)
        check_float(result.rgb, expected[..., :3], dtype)
        check_float(result.alpha, expected[..., 3], dtype)
        check_float(result.normal_rgb, expected[..., 4:], dtype)


@pytest.mark.parametrize('loop', [False, True])
@pytest.mark.parametrize('rate', [1, -1])
def test_boundaries(dtype, loop, rate):
    times = np.array([0, .25, 1.5, 2], dtype)
    display = np.array([-6, -3.25, -.5, 0, .25, 1.5, 2, 2.75, 3, 6.125], dtype)
    uv = np.zeros((len(display), 2), dtype)
    result = sample_texture_sequence(times, *layers(dtype), display, uv, np.ones(display.shape, bool),
                                     period=3, loop=loop, rate=rate)
    for index, time in enumerate(display.tolist()):
        first, second, weight = traverse(times.tolist(), time * rate, loop, 3)
        np.testing.assert_array_equal(result.frames[index], [first, second])
        assert result.valid[index]
        expected = gradient(first, 0, 0) * (1 - weight) + gradient(second, 0, 0) * weight
        actual = np.r_[result.rgb[index], result.alpha[index], result.normal_rgb[index]]
        if first == second:
            assert result.weight[index] == 0
            np.testing.assert_array_equal(actual, expected)
        else:
            check_float(result.weight[index], weight, dtype)
            check_float(actual, expected, dtype)


def test_paused_at_seam(dtype):
    times = np.array([0, .25, 1, 2], dtype)
    delta = np.spacing(dtype(3))
    offset = np.array([3 - delta, 3, 3 + delta, -np.finfo(dtype).tiny], dtype)
    result = sample_texture_sequence(times, *layers(dtype), np.arange(4, dtype=dtype),
                                     np.zeros((4, 2), dtype), np.ones(4, bool),
                                     period=3, rate=0, offset=offset, loop=True)
    np.testing.assert_array_equal(result.frames, [[3, 0], [0, 0], [0, 1], [0, 0]])
    np.testing.assert_array_equal(result.weight, [1 - delta, 0, 4 * delta, 0])
    np.testing.assert_array_equal(result.valid, True)


def test_single_frame(dtype):
    display = np.array([-9, 0, .75, 7], dtype)
    rgb = np.full((1, 1, 1, 3), [255, 0, 85], np.uint8)
    result = sample_texture_sequence(np.zeros(1, dtype), rgb, np.zeros((1, 1, 1), dtype), rgb[..., ::-1],
                                     np.array([True]), display, np.ones((4, 2), dtype), np.ones(4, bool),
                                     loop=True, period=1, rate=-1)
    np.testing.assert_array_equal(result.frames, np.zeros((4, 2), np.intp), strict=True)
    np.testing.assert_array_equal(result.valid, np.ones(4, bool), strict=True)
    np.testing.assert_array_equal(result.weight, 0)
    np.testing.assert_array_equal(result.alpha, 0)
    np.testing.assert_array_equal(result.rgb, np.tile(np.array([1, 0, 1 / 3], dtype), (4, 1)))
    np.testing.assert_array_equal(result.normal_rgb, np.tile(np.array([1 / 3, 0, 1], dtype), (4, 1)))


def test_invalid_layers_and_queries(dtype):
    times = np.array([0, .25, 1, 2], dtype)
    display = np.array([0, .125, .25, .5, 1, 1.5, 2, -.25, np.inf, np.nan], dtype)
    maps = layers(dtype)
    maps[-1][[1, 3]] = False
    for image in maps[:3]:
        image[~maps[-1]] = np.nan
    uv = np.zeros((10, 3, 2), dtype)
    uv[:, 1, 0] = np.inf
    valid = np.ones((10, 3), bool)
    valid[:, 2] = False
    with np.errstate(all='raise'):
        result = sample_texture_sequence(times, *maps, display, uv, valid, period=3, loop=True)
    expected = np.zeros_like(valid)
    expected[[0, 4], 0] = True
    np.testing.assert_array_equal(result.valid, expected, strict=True)
    np.testing.assert_array_equal(result.frames[expected], [[0, 0], [2, 2]])
    np.testing.assert_array_equal(result.frames[~expected], -1)
    np.testing.assert_array_equal(result.weight, 0)
    for output, texture in zip(result[:3], maps[:3], strict=True):
        np.testing.assert_array_equal(output[~expected], 0)
        np.testing.assert_array_equal(output[expected], texture[[0, 2], 0, 0], strict=True)


@pytest.mark.parametrize('times', [[0, 0], [0, 2, 1], [0, np.nan], [0, 3]])
def test_invalid_schedule(dtype, times):
    with pytest.raises(ValueError, match='increasing'):
        sample_texture_sequence(np.array(times, dtype), *layers(dtype, len(times)), np.zeros(1, dtype),
                                np.zeros((1, 2), dtype), np.ones(1, bool), period=3)
