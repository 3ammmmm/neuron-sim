"""Compare all depth fog ports before and after trn2 lowering, then analytic homogeneous paths and independent world-space quadrature."""

import math
from math import prod
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.render.texture.depth_fog.reference import depth_fog
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=['uniform', 'horizontal', 'empty', 'far_zero', 'miss', 'thin', 'opaque',
                        'descent', 'mixed', 'tail'])
def scene(request):
    case = request.param
    count = {'mixed': 7, 'tail': 129}.get(case, 1)
    cameras = 3 if count > 1 else 1
    shape = (count, cameras, 2, 3)
    rng = np.random.default_rng(151)
    pos = rng.uniform(-1, 1, (*shape[:2], 3)).astype(np.float32)
    rotation = np.broadcast_to(np.eye(3, dtype=np.float32), (*shape[:2], 3, 3)).copy()
    rays = np.array([[0, 0, -1], [4, 0, -3], [0, 3, -4], [0, 1e-7, -1],
                     [1, -1e-7, -1], [1, -1, -2]], np.float32).reshape(1, 2, 3, 3)
    depth = np.broadcast_to(np.array([[3, 3, -1], [2, 0, 9]], np.float32), shape).copy()
    ids = np.broadcast_to(np.array([[0, 2**27 + 1, -1], [5, 2, 9]], np.int32), shape).copy()
    rgb = rng.uniform(0, 3, (*shape, 3)).astype(np.float32)
    params = dict(density=.25, fog_rgb=[.5, 1, 2], background_rgb=[1, .25, 0], far=4, falloff=.35)
    if case == 'uniform':
        params.pop('falloff')
    elif case == 'horizontal':
        rotation[:] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        depth[0, 0, 1, 1] = 2
    elif case in ('empty', 'far_zero'):
        pos[..., 2] = -1000
        params['density' if case == 'empty' else 'far'] = 0
    elif case == 'miss':
        ids.fill(-7)
        depth.fill(np.nan)
    elif case == 'thin':
        params.update(density=2.**-27, fog_rgb=[2.**27, 1, 0])
    elif case == 'opaque':
        params.update(density=1000)
    elif case == 'descent':
        pos[..., 2] = 1000
        depth[0, 0, 0, 0] = 1000
        params.update(far=1000, falloff=1)
    else:
        rotation[:, 1] = np.diag([1, -1, -1])
        rotation[:, 2] = [[0, -.6, .8], [1, 0, 0], [0, .8, .6]]
        rays = rng.uniform(-1, 1, (*shape, 3)).astype(np.float32)
        rays[..., 2] = -rng.uniform(.7, 2, shape)
        depth[:] = rng.uniform(0, 6, shape)
        params.update(density=rng.uniform(.05, .5, shape[:2]), far=[2, 3, 5], falloff=[0, .2, .45],
                      height=rng.uniform(-1, 1, shape[:2]), fog_rgb=rng.uniform(0, 2, (*shape[:2], 3)),
                      background_rgb=np.eye(3))
    rgb[ids < 0] = np.nan
    return (pos, rotation, rays, depth, ids, rgb), params


def check(actual, expected, args):
    assert actual._fields == expected._fields
    empty = expected.optical_depth == 0
    for name, value, ref in zip(actual._fields, actual, expected, strict=True):
        assert value.shape == ref.shape and value.dtype == ref.dtype
        if name.startswith('raster_'):
            np.testing.assert_array_equal(value.view(np.uint32), ref.view(np.uint32))
            assert not np.shares_memory(value, args[3]) and not np.shares_memory(value, args[4])
            continue
        np.testing.assert_array_equal(value[~np.isfinite(ref)], ref[~np.isfinite(ref)])
        finite = np.isfinite(ref)
        reference = ref[finite].astype(np.float64)
        error = np.abs(value[finite] - reference) / (1 + np.abs(reference))
        ratio = error.max(initial=0) / (16 * np.finfo(np.float32).eps)
        assert ratio <= 1, name
        if name not in ('distance', 'fog_distance'):
            np.testing.assert_array_equal(value[empty], ref[empty])
        np.testing.assert_array_equal(value[ref == 0], 0)


@pytest.mark.simulator
def test_level1(scene):
    from neuron_sim.render.texture.depth_fog import kernel as fog

    args, params = scene
    expected = depth_fog(*args, **params)
    actual = fog.depth_fog(*args, **params)
    check(actual, expected, args)
    if 'falloff' not in params:
        lengths = np.array([[[[3, 5, 5], [2, 0, 9 * np.sqrt(1.5)]]]])
        bound = 16 * np.finfo(np.float32).eps * (1 + lengths)
        assert (np.abs(actual.distance - lengths) <= bound).all()


@pytest.mark.simulator
def test_level1_pixel_tiles():
    from neuron_sim.render.texture.depth_fog import kernel as fog

    shape = (1, 2, 23, 23)
    pos = np.zeros((1, 2, 3), np.float32)
    rotation = np.broadcast_to(np.eye(3, dtype=np.float32), (1, 2, 3, 3))
    rays = np.full((*shape[1:], 3), -1, np.float32)
    depth = np.linspace(0, 4, prod(shape), dtype=np.float32).reshape(shape)
    ids = np.arange(prod(shape), dtype=np.int32).reshape(shape)
    args = pos, rotation, rays, depth, ids, np.full((*shape, 3), .75, np.float32)
    params = dict(density=[.2, .4], fog_rgb=[1, 2, 3], background_rgb=[0, 0, 0], far=3)
    check(fog.run(*args, **params), depth_fog(*args, **params), args)


@pytest.mark.compiled
def test_level2(scene, tmp_path):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.texture.depth_fog import kernel as fog

    args, params = scene
    data = fog.prepare(*args, **params)
    shape = data.raster_depth.shape
    leaf = fog.build(cameras=shape[1], pixels=prod(shape[2:]))
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    launches = []

    def compiled(*ports):
        folder = tmp_path / str(len(launches))
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, result = compile_trn2(leaf.function, *ports, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= leaf.sbuf_peak <= _conv.CAPACITY
        launches.append(neff)
        return result

    with patch.object(leaf, 'simulate_batch', compiled):
        actual = leaf.simulate(data)
    assert len(launches) == (shape[0] + 127) // 128
    check(actual, depth_fog(*args, **params), args)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_check(actual, expected, dtype):
    expected = np.asarray(expected, np.float64)
    assert actual.dtype == dtype and actual.shape == expected.shape
    error = np.abs(actual.astype(np.float64) - expected) / (1 + np.abs(expected))
    ratio = error.max() / (16 * np.finfo(dtype).eps)
    assert ratio <= 1


def reference_scene(dtype):
    depth = np.array([[[3, 3, 0, -1, 9]]], dtype)
    ids = np.array([[[0, 7, 1, -1, 8]]], np.int32)
    rays = np.array([[[0, 0, -1], [4, 0, -3], [1, 1, -1], [0, 3, -4], [0, 0, -2]]], dtype)
    rgb = np.full((*depth.shape, 3), [2, 0, 0.5], dtype)
    rgb[ids < 0] = np.nan
    return np.zeros((1, 1, 3), dtype), np.eye(3, dtype=dtype)[None, None], rays, depth, ids, rgb


def test_uniform_oblique_and_far(dtype):
    args = reference_scene(dtype)
    result = depth_fog(*args, density=0.25, fog_rgb=[0, 1, 2], background_rgb=[1, 3, 0], far=4)
    lengths = np.array([[[3, 5, 0, 5, 4]]], np.float64)
    reference_check(result.distance, [[[3, 5, 0, 5, 9]]], dtype)
    reference_check(result.fog_distance, lengths, dtype)
    reference_check(result.optical_depth, lengths / 4, dtype)
    transmission = np.exp(-lengths / 4)
    reference_check(result.transmittance, transmission, dtype)
    scattered = (1 - transmission[..., None]) * [0, 1, 2]
    reference_check(result.inscatter_rgb, scattered, dtype)
    base = np.array([[[[2, 0, 0.5]] * 3 + [[1, 3, 0], [2, 0, 0.5]]]])
    reference_check(result.linear_rgb, base * transmission[..., None] + scattered, dtype)
    for output, original in ((result.raster_depth, args[3]), (result.raster_geomid, args[4])):
        np.testing.assert_array_equal(output, original, strict=True)
        assert not np.shares_memory(output, original)


@pytest.mark.parametrize(('density', 'far'), [(0, 10), (2, 0)])
def test_empty_path(dtype, density, far):
    args = reference_scene(dtype)
    args[0][..., 2] = -1000
    with np.errstate(all='raise'):
        result = depth_fog(*args, density=density, far=far, falloff=3, fog_rgb=[2, 3, 1], background_rgb=[0, 1, 0])
    np.testing.assert_array_equal(result.optical_depth, 0)
    np.testing.assert_array_equal(result.transmittance, 1)
    np.testing.assert_array_equal(result.inscatter_rgb, 0)
    expected = args[-1].copy()
    expected[args[4] < 0] = [0, 1, 0]
    np.testing.assert_array_equal(result.linear_rgb, expected, strict=True)


def test_horizontal_limit(dtype):
    args = reference_scene(dtype)
    args[1][0, 0] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    args[2][0, :3] = [[0, 0, -1], [0, 1e-7, -1], [0, -1e-7, -1]]
    args[3][0, 0, :3] = 2
    with np.errstate(all='raise'):
        result = depth_fog(*args, density=0.5, far=4, falloff=1, fog_rgb=[1, 1, 1], background_rgb=[0, 0, 0])
    slope = float(args[2][0, 1, 1])
    scale = math.hypot(1, slope)
    expected = [1, *[scale * math.expm1(delta) / delta for delta in (-2 * slope, 2 * slope)]]
    reference_check(result.optical_depth[0, 0, :3], expected, dtype)


def test_descent_from_thin_air(dtype):
    args = reference_scene(dtype)
    args[0][..., 2] = 1000
    args[3][0, 0, 0] = 1000
    with np.errstate(all='raise'):
        result = depth_fog(*args, density=0.5, far=1000, falloff=1, fog_rgb=[1, 0, 0], background_rgb=[0, 0, 0])
    reference_check(result.optical_depth[0, 0, :1], [0.5], dtype)
    reference_check(result.transmittance[0, 0, :1], [math.exp(-0.5)], dtype)


def test_thin_scattering_and_opaque_limit(dtype):
    args = reference_scene(dtype)
    thin = np.finfo(dtype).eps / 16
    result = depth_fog(*args, density=thin, far=5, fog_rgb=[1 / thin, 0, 0], background_rgb=[0, 0, 0])
    reference_check(result.inscatter_rgb[0, 0, 0], [-math.expm1(-3 * thin) / thin, 0, 0], dtype)
    opaque = depth_fog(*args, density=1000, far=5, fog_rgb=[1, 2, 3], background_rgb=[0, 0, 0])
    np.testing.assert_array_equal(opaque.transmittance, [[[0, 0, 1, 0, 0]]])
    np.testing.assert_array_equal(opaque.linear_rgb[0, 0, 2], args[-1][0, 0, 2])
    np.testing.assert_array_equal(opaque.linear_rgb[0, 0, 3], [1, 2, 3])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_world_quadrature(dtype, count):
    rng = np.random.default_rng(51)
    shape = (count, 3, 2, 3)
    pos = rng.uniform(-2, 2, (*shape[:2], 3)).astype(dtype)
    rotation = np.broadcast_to(np.eye(3, dtype=dtype), (*shape[:2], 3, 3)).copy()
    rotation[:, 1] = np.diag([1, -1, -1])
    rotation[:, 2] = [[0, -0.6, 0.8], [1, 0, 0], [0, 0.8, 0.6]]
    rays = rng.uniform(-1, 1, (*shape, 3)).astype(dtype)
    rays[..., 2] = -1
    depth = rng.uniform(0.1, 6, shape).astype(dtype)
    ids = rng.integers(-1, 4, shape, dtype=np.int64)
    depth[ids < 0] = -1
    rgb = rng.uniform(0, 3, (*shape, 3)).astype(dtype)
    background = rng.uniform(0, 2, (3, 3)).astype(dtype)
    fog = rng.uniform(0, 2, (count, 3, 3)).astype(dtype)
    far = np.array([3, 4, 5], dtype)
    density = rng.uniform(0.02, 0.5, shape[:2]).astype(dtype)
    falloff = np.array([0.25, 0.75, 0.5], dtype)
    result = depth_fog(pos, rotation, rays, depth, ids, rgb, density=density, far=far,
                       fog_rgb=fog, background_rgb=background, falloff=falloff, height=0.75)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    reference = np.empty((4, *shape))
    scattered = np.empty((*shape, 3))
    color = np.empty_like(scattered)
    for pixel in np.ndindex(shape):
        env, cam = pixel[:2]
        matrix = rotation[env, cam].astype(float)
        world = matrix @ rays[pixel].astype(float)
        unit = world / math.hypot(*world)
        cosine = -unit @ matrix[:, 2]
        hit = ids[pixel] >= 0
        distance = float(depth[pixel] if hit else far[cam]) / cosine
        length = min(distance, float(far[cam]) / cosine)
        heights = float(pos[env, cam, 2]) + unit[2] * (nodes + 1) * length / 2
        samples = float(density[env, cam]) * np.exp(float(falloff[cam]) * (0.75 - heights))
        thickness = float(weights @ samples) * length / 2
        transmission = math.exp(-thickness)
        reference[(slice(None), *pixel)] = distance, length, thickness, transmission
        scattered[pixel] = fog[env, cam].astype(float) * (1 - transmission)
        base = rgb[pixel] if hit else background[cam]
        color[pixel] = base.astype(float) * transmission + scattered[pixel]
    for field, expected in zip(result[2:6], reference, strict=True):
        reference_check(field, expected, dtype)
    reference_check(result.inscatter_rgb, scattered, dtype)
    reference_check(result.linear_rgb, color, dtype)
    np.testing.assert_array_equal(result.raster_depth, depth, strict=True)
    np.testing.assert_array_equal(result.raster_geomid, ids, strict=True)
