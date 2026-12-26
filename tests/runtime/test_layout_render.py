from importlib import import_module

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, layout, loader
from tests.support import fixtures as testing


@pytest.fixture
def render():
    return import_module('neuron_sim.runtime.layout_render')


def scene(world):
    return mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{world}</worldbody></mujoco>')


def test_discovery(render):
    names = {f'ray_{suffix}' for suffix in ('pnt', 'vec', 'dist', 'geomid')}
    names.update(f'raster_{suffix}' for suffix in ('depth', 'geomid', 'rgb', 'normal'))
    assert {spec.name for spec in render.FIELDS} == names
    discovered = layout.table(None)
    assert all(discovered[spec.name] is spec and spec.get is None for spec in render.FIELDS)
    assert flags.bit('RASTER_OVERFLOW') == 24
    idx = flags.counter_index('raster_overflow')
    counts = np.arange(2 * (idx + 1), dtype=np.int32).reshape(2, -1)
    np.testing.assert_array_equal(flags.counters(counts)['raster_overflow'], counts[:, idx])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_exchange_and_replace(render, dtype):
    source = scene('<camera resolution="50 30"/>')
    model = loader.put_model(source).cast(dtype)
    data = loader.put_data(source, [mujoco.MjData(source) for _ in range(2)], model, dtype)
    exported = loader.get_data(model, data)
    image = (2, 1, 30, 50)
    for name, shape, kind, value in (
        ('ray_pnt', (2, 0, 3), dtype, 0), ('ray_vec', (2, 0, 3), dtype, 0),
        ('ray_dist', (2, 0), dtype, -1), ('ray_geomid', (2, 0), np.int32, -1),
        ('raster_depth', image, dtype, -1), ('raster_geomid', image, np.int32, -1),
        ('raster_rgb', (*image, 3), dtype, 0), ('raster_normal', (*image, 3), dtype, 0),
    ):
        expected = np.full(shape, value, dtype=kind)
        np.testing.assert_array_equal(exported[name], expected, strict=True)
        np.testing.assert_array_equal(getattr(data, name), expected, strict=True)
        assert getattr(data, name).flags.writeable
    points = np.arange(2 * 48 * 3, dtype=dtype).reshape(2, 48, 3)
    modified = data.replace(ray_pnt=points, ray_vec=-points)
    np.testing.assert_array_equal(loader.get_data(model, modified)['ray_vec'], -points, strict=True)
    tiles = list(render.ray_tiles(modified.ray_pnt, modified.ray_vec))
    assert [tile.valid.sum() for tile in tiles] == [48, 48]
    assert layout.tile_shape(layout.table(model)['ray_pnt'], model, 1)[2:] == (0, 3)
    assert not hasattr(model, 'nray')


@pytest.mark.parametrize('first,second', [('50 30', '30 50'), ('641 479', '803 607')])
def test_camera_resolution_mismatch(first, second):
    source = scene(f'<camera resolution="{first}"/><camera resolution="{second}"/>')
    with pytest.raises(ValueError, match='cam_resolution.*identical'):
        loader.put_model(source)


def test_no_cameras(render):
    model = loader.put_model(scene(''))
    data = loader.make_data(model, 7)
    assert data.raster_normal.shape == (7, 0, 0, 0, 3)
    origins, directions = render.camera_rays(model, data.cam_xpos, data.cam_xmat)
    assert origins.shape == (7, 0, 3) and directions.shape == data.raster_normal.shape
    assert render.sbuf_bytes_raster(model) == 0


def test_pixel_centers(render):
    model = loader.put_model(scene('<camera resolution="5 3" fovy="90"/>'))
    directions = render.pixel_dir(model, 0)
    assert not directions.flags.writeable
    for row, col, x, y in [(0, 0, -4, 2), (0, 4, 4, 2), (2, 0, -4, -2), (2, 4, 4, -2), (1, 2, 0, 0)]:
        expected = np.array([x, y, -3]) / np.sqrt(x*x + y*y + 9)
        np.testing.assert_allclose(directions[row, col], expected, rtol=0, atol=np.finfo(float).eps)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_humanoid_camera_rays(render, dtype):
    from tests.support.mujoco_reference import segments

    source = testing.model('humanoid')
    assert source.ncam == 3
    height, width = segments.RASTER_HW
    source.cam_resolution[:] = (width, height)
    sources = testing.staged(source, testing.states(source, 2, seed=13), 'mj_forward')
    model = loader.put_model(source).cast(dtype)
    data = loader.put_data(source, sources, model, dtype)
    origins, directions = render.camera_rays(model, data.cam_xpos, data.cam_xmat)
    assert directions.shape == (2, 3, height, width, 3) and directions.dtype == dtype
    for env, state in enumerate(sources):
        for cam in range(source.ncam):
            origin, unit, depth_factor = segments.camera_rays(source, state, cam)
            np.testing.assert_array_equal(origins[env, cam], origin.astype(dtype), strict=True)
            np.testing.assert_allclose(directions[env, cam], unit, atol=4*np.finfo(dtype).eps, rtol=0)
            np.testing.assert_allclose(-render.pixel_dir(model, cam)[..., 2], depth_factor,
                                       atol=2*np.finfo(dtype).eps, rtol=0)


@pytest.mark.parametrize('height,width', [(24, 32), (64, 64), (30, 50), (0, 10)])
def test_screen_tiles(render, height, width):
    indices, valid, centers = render.screen_tiles(height, width)
    np.testing.assert_array_equal(np.sort(indices[valid]), np.arange(height * width))
    assert indices.shape == valid.shape == (((height + 7)//8) * ((width + 15)//16), 128)
    assert np.all(indices[~valid] == -1)
    for tile, origin in enumerate((row, col) for row in range(0, height, 8) for col in range(0, width, 16)):
        top, left = origin
        expected = [row * width + col if row < height and col < width else -1
                    for row in range(top, top + 8) for col in range(left, left + 16)]
        np.testing.assert_array_equal(indices[tile], expected)
        np.testing.assert_array_equal(centers[tile], [(top + min(top + 8, height))/2, (left + min(left + 16, width))/2])


@pytest.mark.parametrize('nray', [0, 1, 128, 129])
def test_ray_tiles(render, nray):
    points = np.arange(2 * nray * 3, dtype=np.float32).reshape(2, nray, 3)
    tiles = list(render.ray_tiles(points, -points))
    assert [(tile.env, tile.start) for tile in tiles] == [
        (env, start) for env in range(2) for start in range(0, nray, 128)]
    for tile in tiles:
        expected = points[tile.env, tile.start:tile.start + 128]
        np.testing.assert_array_equal(tile.valid, np.arange(128) < len(expected))
        np.testing.assert_array_equal(tile.pnt[tile.valid], expected, strict=True)
        np.testing.assert_array_equal(tile.vec[tile.valid], -expected, strict=True)
        assert np.all(tile.vec[~tile.valid] == 0)
        assert np.all(tile.dist == -1) and np.all(tile.geomid == -1)


@pytest.mark.parametrize('options,expected', [
    ({}, [True, True, True, False, True]),
    ({'flg_static': False}, [False, False, True, False, True]),
    ({'bodyexclude': 2}, [True, True, False, False, False]),
    ({'geomgroup': (0, 0, 1, 0, 0, 0)}, [False, False, True, False, False]),
])
def test_geom_filters(render, options, expected):
    source = mujoco.MjModel.from_xml_string('''<mujoco><asset><material name="m"/></asset><worldbody>
        <geom size=".1"/><body><geom size=".1"/></body><body><freejoint/><geom size=".1" group="2"/>
        <geom size=".1" group="2" rgba="1 1 1 0"/><geom size=".1" rgba="1 1 1 0" material="m"/>
        </body></worldbody></mujoco>''')
    mask = render.ray_geom_mask(loader.put_model(source), render.RayOptions(**options))
    np.testing.assert_array_equal(mask, np.array(expected), strict=True)


def test_tile_budgets(render):
    model = loader.put_model(scene('<camera/><geom size=".1"/>'))
    assert render.BIN_CAPACITY == 128
    assert render.sbuf_bytes_ray(model, 0) == 0
    for nray in (1, 128, 129):
        assert render.sbuf_bytes_ray(model, nray) == 128 * 36 + 48
    assert render.sbuf_bytes_raster(model) == 128 * 52 + 8 + 48 + 48 + 128 * 8
