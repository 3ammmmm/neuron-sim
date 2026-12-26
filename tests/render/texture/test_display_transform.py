"""Compare both physical display paths against the float32 reference, then scalar display reference and exact boundary checks."""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.texture.display_transform.reference import display_transform
from tests.support import compiled
from tests.support.chip_probe import resources

CASES = ('order', 'black', 'hdr', 'overflow', 'branches', 'half', 'negative', 'background',
         'nan', 'posinf', 'neginf', 'shared', 'frames', 'single', 'varied', 'tail')


def scene(case):
    count = {'single': 1, 'varied': 7, 'tail': 129}.get(case, 2)
    if case in ('single', 'varied', 'tail'):
        rng = np.random.default_rng(42)
        shape = (count, 3, 2, 4)
        rgb = rng.uniform(-.5, 5, (*shape, 3)).astype(np.float32)
        gains = rng.uniform(0, 3, shape[:2]).astype(np.float32)
        return rgb, gains, rng.random(shape) > .2
    rgb = np.full((count, 2, 4, 3), [.25, 1, 4], np.float32)
    gains = np.array([[4, 1], [.5, 2]], np.float32)
    valid = np.ones(rgb.shape[:-1], bool)
    if case == 'order':
        return rgb[:, :, 0], gains, valid[:, :, 0]
    if case == 'black':
        rgb[:] = 0
        valid[:, 0, 0] = False
        return rgb[:, :1], gains[:, :1], valid[:, :1]
    elif case == 'hdr':
        rgb[:, :, 0] = [1e4, 1e20, 1e38]
        rgb[:, :, 1] = [1e-10, 1e-6, 1e-3]
    elif case == 'overflow':
        rgb[0, 0, 0] = np.finfo(np.float32).max
        rgb[1, 1, 1] = [1, np.finfo(np.float32).max, -1]
    elif case == 'branches':
        tones = np.array([[.001, .00312, .0031308], [.00314, .01, .18]], np.float32)
        rgb[0, 1, :2] = tones / (1 - tones)
    elif case == 'half':
        tone = 2.5 / 255 / 12.92
        center = np.float32(tone / (1 - tone))
        rgb[0, 1, 0] = [np.nextafter(center, np.float32(0)), center, np.nextafter(center, np.float32(1))]
    elif case == 'negative':
        rgb[..., 0] = -3
        gains[1] = [-2, 0]
    elif case == 'background':
        valid[:, :, 1::2] = False
        rgb[~valid] = [np.nan, np.inf, -np.inf]
    elif case in ('nan', 'posinf', 'neginf'):
        bad = {'nan': np.nan, 'posinf': np.inf, 'neginf': -np.inf}[case]
        for channel in range(3):
            rgb[0, 0, channel, channel] = bad
        gains[1, 1] = bad
    elif case == 'shared':
        gains = gains[0]
        rgb[1] *= 2
    return rgb, gains, valid


def check(actual, expected):
    from neuron_sim.render.texture.display_transform import kernel as display

    for name, value, target in zip(display.BINDING.writes, actual, expected, strict=True):
        if name in ('alpha', 'rgba8'):
            np.testing.assert_array_equal(value, target, strict=True)
            continue
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        np.testing.assert_array_equal(np.isfinite(value), np.isfinite(target))
        assert np.isfinite(value).all()
        np.testing.assert_array_equal(value[target == 0], 0)
        if name != 'exposed':
            assert np.all((value >= 0) & (value <= 1))
        reference = target.astype(np.float64)
        error = np.abs(value - reference) / (1 + np.abs(reference))
        worst = np.unravel_index(error.argmax(), error.shape)
        assert error[worst] <= 16 * np.finfo(np.float32).eps


def compiled_batch(kernel, inputs, folder):
    from nki import _config

    compile_trn2 = compiled.namespace()['compile_trn2']
    folder.mkdir()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
        path, outputs = compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(path).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= 212984
    assert report['instructions']['DMA'] == 8
    return outputs


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', CASES)
def test_display(level, case, tmp_path):
    from neuron_sim.render.texture.display_transform import kernel as display

    rgb, gains, valid = scene(case)
    model, data = display.bind(rgb, gains, valid)
    kernel = display.build(model, G=2 if case == 'shared' else 1)
    assert 0 < kernel.sbuf_peak <= 212984
    for frame in range(2 if case == 'frames' else 1):
        if frame:
            gains[0] = [.125, 8]
            valid[1, 0, 0] = False
            rgb[1, 1, 2] = [0, 2, .5]
        expected = display_transform(rgb, gains, valid, quantize=True)
        if case == 'order':
            np.testing.assert_array_equal(expected.rgba8[0, 0], [188, 231, 248, 255])
        if case == 'half':
            np.testing.assert_array_equal(expected.rgba8[0, 1, 0], [2, 3, 3, 255])
        for batch, inputs in enumerate(kernel.batches(data)):
            if level == 'nki':
                outputs = kernel.simulate_batch(*inputs)
            else:
                outputs = compiled_batch(kernel, inputs, tmp_path / f'{frame}-{batch}')
            size = 128 * kernel.G
            indices = batch * size + np.arange(size)
            indices[indices >= data.nenv] = 0
            targets = tuple(field[indices] for field in expected)
            actual = []
            for output, target, width in zip(outputs, targets, (3, 3, 3, 1, 4), strict=True):
                assert output.shape == (128, kernel.G, model.cameras * model.pixels, width)
                if target.dtype == np.uint8:
                    assert output.dtype == np.int32
                    np.testing.assert_array_equal(output.reshape(target.shape), target)
                else:
                    assert output.dtype == np.float32
                actual.append(output.reshape(target.shape).astype(target.dtype, copy=False))
            check(actual, targets)
        if level == 'nki' and case in ('tail', 'shared'):
            floating = display.display_transform(rgb, gains, valid)
            assert floating.rgba8 is None and floating.alpha.shape == valid.shape
            packed = display.display_transform(rgb, gains, valid, quantize=True)
            check(packed, expected)
            for value, target in zip(floating[:4], packed[:4], strict=True):
                np.testing.assert_array_equal(value, target, strict=True)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check_pixels(rgb, exposure, valid):
    with np.errstate(all="raise"):
        result = display_transform(rgb, exposure, valid, quantize=True)
    expected = np.zeros((3, *rgb.shape), np.float64)
    alpha = np.zeros(valid.shape, rgb.dtype)
    image = np.zeros((*valid.shape, 4), np.uint8)
    for pixel in np.ndindex(valid.shape):
        gain = float(exposure[pixel[1]] if exposure.ndim == 1 else exposure[pixel[:2]])
        if not valid[pixel] or not math.isfinite(gain) or not all(map(math.isfinite, rgb[pixel])):
            continue
        alpha[pixel] = 1
        image[pixel][3] = 255
        for channel, value in enumerate(rgb[pixel]):
            light = min(max(float(value), 0) * max(gain, 0), float(np.finfo(rgb.dtype).max))
            tone = light / (light + 1)
            code = 12.92 * tone if tone <= 0.0031308 else 1.055 * math.pow(tone, 5 / 12) - 0.055
            expected[(slice(None), *pixel, channel)] = light, tone, code
            image[pixel][channel] = math.floor(255 * code + 0.5)
    for actual, reference in zip(result[:3], expected, strict=True):
        assert actual.shape == rgb.shape and actual.dtype == rgb.dtype
        error = np.abs(actual.astype(np.float64) - reference) / (1 + np.abs(reference))
        assert np.max(error) <= 16 * np.finfo(rgb.dtype).eps
        np.testing.assert_array_equal(actual[alpha == 0], 0)
    for field in (result.mapped, result.encoded):
        assert np.all((field >= 0) & (field <= 1))
    np.testing.assert_array_equal(result.alpha, alpha, strict=True)
    np.testing.assert_array_equal(result.rgba8, image, strict=True)
    return result


@pytest.mark.parametrize("count", [1, 7, 129])
def test_camera_batch(dtype, count):
    rng = np.random.default_rng(42)
    shape = (count, 3, 2, 4)
    rgb = rng.uniform(-0.5, 5, (*shape, 3)).astype(dtype)
    gain = rng.uniform(0, 3, shape[:2]).astype(dtype)
    valid = rng.random(shape) > 0.2
    check_pixels(rgb, gain, valid)


def test_shared_gain_and_frames(dtype):
    rgb = np.ones((2, 4, 3, 3), dtype)
    valid = np.ones(rgb.shape[:-1], bool)
    gain = np.array([-2, 0, 1, 8], dtype)
    first = check_pixels(rgb, gain, valid)
    np.testing.assert_array_equal(first.exposed[1, :, 0, 0], [0, 0, 1, 8])
    gain[:] = 2
    valid[0] = False
    rgb[1] = -1
    second = check_pixels(rgb, gain, valid)
    np.testing.assert_array_equal(second.encoded, 0)
    np.testing.assert_array_equal(first.alpha, 1)


def test_mapping_order(dtype):
    rgb = np.array([[[0.25, 1, 4]]], dtype)
    result = check_pixels(rgb, np.array([4], dtype), np.array([[True]]))
    np.testing.assert_array_equal(result.exposed, [[[1, 4, 16]]])
    assert result.mapped[0, 0, 0] == 0.5
    np.testing.assert_array_equal(result.rgba8, [[[188, 231, 248, 255]]])


def test_black_white_hdr(dtype):
    high = np.finfo(dtype).max
    rgb = np.array([[[[0, 0, 0], [1, 1, 1], [-5, 0.5, high], [high, high, high]]]], dtype)
    result = check_pixels(rgb, np.array([2], dtype), np.ones((1, 1, 4), bool))
    np.testing.assert_array_equal(result.rgba8[0, 0, 0], [0, 0, 0, 255])
    np.testing.assert_array_equal(result.rgba8[0, 0, -1], 255)
    assert result.exposed[0, 0, 2, 2] == high


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_bad_pixel_isolation(dtype, bad):
    rgb = np.ones((2, 2, 5, 3), dtype)
    rgb[0, 0, :3, :] = [[bad, 1, 1], [1, bad, 1], [1, 1, bad]]
    gain = np.array([[1, bad], [2, 3]], dtype)
    valid = np.ones(rgb.shape[:-1], bool)
    valid[0, 0, 3] = False
    result = check_pixels(rgb, gain, valid)
    np.testing.assert_array_equal(result.alpha[0, 0], [0, 0, 0, 0, 1])
    np.testing.assert_array_equal(result.alpha[1], 1)


def test_srgb_branches(dtype):
    tones = np.array([0.001, 0.00312, 0.00314, 0.01, 0.18, 0.75], dtype).reshape(1, 2, 3)
    rgb = tones / (1 - tones)
    result = check_pixels(rgb, np.ones(2, dtype), np.ones((1, 2), bool))
    low = result.mapped[0, 0, :2]
    np.testing.assert_array_equal(result.encoded[0, 0, :2], low * dtype(12.92))
    assert result.encoded[0, 0, 2] != result.mapped[0, 0, 2] * dtype(12.92)


def test_half_up(dtype):
    tone = 2.5 / 255 / 12.92
    center = dtype(tone / (1 - tone))
    rgb = np.array([[[np.nextafter(center, dtype(0)), center, np.nextafter(center, dtype(1))]]])
    result = display_transform(rgb, np.ones(1, dtype), np.array([[True]]), quantize=True)
    below, tie, above = result.encoded[0, 0] * 255
    assert below < tie == 2.5 < above
    np.testing.assert_array_equal(result.rgba8, [[[2, 3, 3, 255]]])


def test_float_only(dtype):
    rgb = np.array([[[0.001, 0.2, 0.9]]], dtype)
    gain = np.ones(1, dtype)
    valid = np.array([[True]])
    for field in (rgb, gain, valid):
        field.flags.writeable = False
    floating = display_transform(rgb, gain, valid)
    assert floating.rgba8 is None
    packed = check_pixels(rgb, gain, valid)
    for actual, expected in zip(floating[:4], packed[:4], strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
