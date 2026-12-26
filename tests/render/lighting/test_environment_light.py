"""Closed-form directions and independent scalar environment filtering.
"""

import math

import numpy as np
import pytest

from neuron_sim.render.lighting.environment_light import environment_light


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def scene(dtype, shape=(1,)):
    row, col = np.indices((4, 8), dtype=dtype) + 0.5
    gradient = np.stack((col / 8, row / 4, col / 8 + row / 4), axis=-1)
    return dict(normal=np.tile(np.array([2, 0, 0], dtype), (*shape, 1)),
                view=np.tile(np.array([3, -3, 0], dtype), (*shape, 1)),
                valid=np.ones(shape, bool), base_rgb=np.ones((*shape, 3), dtype),
                mat_specular=np.full(shape, 0.5, dtype), roughness=np.zeros(shape, dtype),
                env_xmat=np.eye(3, dtype=dtype), levels=[gradient])


def check(data, diffuse, specular, mask=None):
    if mask is None:
        mask = data['valid'].copy()
    dtype = data['normal'].dtype
    shape = data['normal'].shape
    diffuse, specular = (np.broadcast_to(np.asarray(color, np.float64), shape) for color in (diffuse, specular))
    rgb = np.zeros(shape)
    rgb[mask] = data['base_rgb'][mask] * diffuse[mask] + data['mat_specular'][mask, None] * specular[mask]
    with np.errstate(all='raise'):
        *colors, hit = environment_light(**data)
    np.testing.assert_array_equal(hit, mask, strict=True)
    for actual, expected in zip(colors, (diffuse, specular, rgb), strict=True):
        assert actual.dtype == dtype and actual.shape == shape
        np.testing.assert_array_equal(actual[~mask], np.zeros_like(actual[~mask]))
        ratio = np.abs(actual.astype(float) - expected) / ((1 + np.abs(expected)) * 16 * np.finfo(dtype).eps)
        assert ratio.max() <= 1


def test_reflection_gradient(dtype):
    data = scene(dtype)
    data['base_rgb'][:] = [0, 0.25, 2]
    check(data, [0.5, 0.5, 1], [0.625, 0.5, 1.125])


def test_rotation(dtype):
    data = scene(dtype)
    data['env_xmat'][:] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    check(data, [0.25, 0.5, 0.75], [0.375, 0.5, 0.875])


@pytest.mark.parametrize('side', [-1, 0, 1])
def test_seam(dtype, side):
    data = scene(dtype)
    data['normal'][:] = data['view'][:] = [-1, side * math.tan(math.pi / 16), 0]
    red = 0.5 + side * 7 / 32
    color = [red, 0.5, red + 0.5]
    check(data, color, color)


@pytest.mark.parametrize('sign', [-1, 1])
def test_poles(dtype, sign):
    data = scene(dtype)
    data['normal'][:] = data['view'][:] = [-0.0, 0, sign]
    green = 0.5 - sign * 0.375
    color = [0.5, green, green + 0.5]
    check(data, color, color)


def test_roughness(dtype):
    data = scene(dtype, (1, 7))
    data['levels'] = [np.full((1, 1, 3), value, dtype) for value in (1, 3, 9)]
    data['roughness'][:] = [-1, 0, 0.125, 0.5, 0.875, 1, 2]
    expected = np.array([1, 1, 1.5, 3, 7.5, 9, 9])[:, None]
    check(data, 1, expected)
    np.testing.assert_array_equal(environment_light(**data)[1], np.broadcast_to(expected, (1, 7, 3)))


def test_background_and_black(dtype):
    data = scene(dtype, (7,))
    data['valid'][0] = False
    data['base_rgb'][0] = np.nan
    data['normal'][1] = 0
    data['view'][2] = 0
    data['view'][3] = np.inf
    data['roughness'][4] = np.nan
    data['mat_specular'][5] = np.inf
    mask = np.arange(7) == 6
    check(data, mask[:, None] * [0.5, 0.5, 1], mask[:, None] * [0.625, 0.5, 1.125], mask)
    data['levels'][0].fill(0)
    check(data, 0, 0, mask)


def test_all_background(dtype):
    data = scene(dtype, (1, 2, 3))
    data['valid'].fill(False)
    data['normal'].fill(np.nan)
    data['view'].fill(np.inf)
    check(data, 0, 0)


def scalar_sample(texture, direction):
    height, width = texture.shape[:2]
    east, north, up = direction
    col = (math.degrees(math.atan2(north, east)) + 180) * width / 360 - 0.5
    row = (0.5 - math.asin(up / math.hypot(*direction)) / math.pi) * height - 0.5
    color = np.zeros(3)
    for vertical in (math.floor(row), math.floor(row) + 1):
        for horizontal in (math.floor(col), math.floor(col) + 1):
            texel = texture[min(max(vertical, 0), height - 1), horizontal % width]
            color += texel.astype(float) * (1 - abs(vertical - row)) * (1 - abs(horizontal - col))
    return color / 255 if texture.dtype == np.uint8 else color


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_multicamera(dtype, nenv):
    rng = np.random.default_rng(41)
    data = scene(dtype, (nenv, 2, 2, 3))
    for key in ('normal', 'view'):
        data[key][:] = rng.normal(size=data[key].shape)
    for key in ('base_rgb', 'mat_specular', 'roughness'):
        data[key][:] = rng.random(data[key].shape)
    data['valid'][:, 1, 0, 1] = False
    data['env_xmat'] = np.empty((nenv, 3, 3), dtype)
    for index, angle in enumerate(np.arange(nenv) + 0.3):
        sine, cosine = math.sin(angle), math.cos(angle)
        data['env_xmat'][index] = [[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]]
    levels = [rng.random((5, 9, 3)).astype(dtype), rng.integers(256, size=(2, 4, 3), dtype=np.uint8),
              rng.random((1, 2, 3)).astype(dtype)]
    data['levels'] = levels
    diffuse = np.zeros(data['normal'].shape)
    specular = np.zeros_like(diffuse)
    for pixel in np.ndindex(data['valid'].shape):
        if not data['valid'][pixel]:
            continue
        axes = data['env_xmat'][pixel[0]].astype(float).T
        normal = data['normal'][pixel].astype(float)
        mirror = 2 * np.outer(normal, normal) / (normal @ normal) - np.eye(3)
        reflection = axes @ mirror @ data['view'][pixel]
        diffuse[pixel] = scalar_sample(levels[0], axes @ normal)
        lod = 2 * float(data['roughness'][pixel])
        lower, upper = math.floor(lod), math.ceil(lod)
        first = scalar_sample(levels[lower], reflection)
        second = scalar_sample(levels[upper], reflection)
        specular[pixel] = first + (lod - lower) * (second - first)
    check(data, diffuse, specular)
