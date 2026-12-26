"""Enumerate logical records independently of the packed address calculation."""

from itertools import product

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader, step_extension
from neuron_sim.render.lighting import step_shadow
from neuron_sim.render.lighting.render_extension_shard_layout import build
from neuron_sim.runtime.shard.shard_assignment import Shard, assign_shards

RESOLUTIONS = ((3, 2), (2, 4), (1, 3))
PIXELS = [(cam, row, col) for cam, (width, height) in enumerate(RESOLUTIONS)
          for row, col in product(range(height), range(width))]


def scene(resolutions=RESOLUTIONS):
    cameras = ''.join(f'<camera resolution="{width} {height}"/>' for width, height in resolutions)
    return mujoco.MjModel.from_xml_string(f'''
        <mujoco>
          <asset><material name="first"/><material name="second"/><material name="third"/></asset>
          <worldbody>{cameras}<light/><light/>
            <geom size=".1" material="third"/><geom size=".2" material="first"/>
            <geom size=".3"/><geom size=".4" material="second"/>
          </worldbody>
        </mujoco>''')


@pytest.fixture(scope='module')
def model():
    return scene()


def check(address, launch, local, global_start, size):
    assert address.shard == launch
    assert address.local_span == slice(local, local + size)
    assert address.global_span == slice(global_start, global_start + size)


@pytest.mark.parametrize('nenv,width', [(0, 128), (1, 128), (7, 3), (128, 128), (129, 128), (259, 128)])
def test_enumerate(model, nenv, width):
    order = np.random.default_rng(1426).permutation(nenv).tolist()
    shards = assign_shards(nenv, [7, 3], [width], env_ids=order)
    layout = build(model, nenv, shards)
    assert len(layout.locations) == nenv
    assert layout.pixels == len(PIXELS)
    for position, env in enumerate(order):
        launch, local = divmod(position, width)
        assert layout.local(env) == (launch, local)
        assert layout.global_id(launch, local) == env
        for cam in range(3):
            check(layout.frame(env, cam), launch, local * 3 + cam, env * 3 + cam, 1)
        for pixel, (cam, row, col) in enumerate(PIXELS):
            source = local * len(PIXELS) + pixel
            target = env * len(PIXELS) + pixel
            for name, size in [('raster_geomid', 1), ('raster_uv', 2), ('raster_rgb', 3), ('shadow_position', 3)]:
                check(layout.image(name, env, cam, row, col), launch, source * size, target * size, size)
            for light in range(2):
                for name in ('shadow_visibility', 'shadow_ray_geomid'):
                    check(layout.image(name, env, cam, row, col, light), launch,
                          source * 2 + light, target * 2 + light, 1)
    if nenv % width:
        for row in range(nenv % width, width):
            with pytest.raises(ValueError):
                layout.global_id(len(shards) - 1, row)


@pytest.mark.parametrize('frame', [0, 1, 2])
def test_reassemble_current_frame(model, frame):
    groups = ((4, 0, 3), (2, 1))
    shards = tuple(Shard(core, 4, ids) for core, ids in enumerate(groups))
    layout = build(model, 5, shards, dynamic_tables=('geom_matid', 'mat_rgba', 'mat_texid'))
    shape = (5, len(PIXELS))
    reference = dict(shadow_geomid=np.empty(shape, np.int32), shadow_ray_geomid=np.empty((*shape, 2), np.int32),
                     shadow_visibility=np.empty((*shape, 2), bool), raster_uv=np.empty((*shape, 2), np.float32),
                     shadow_rgb=np.empty((*shape, 3), np.float32))
    expected_matid = np.empty(shape, np.int32)
    for env, (pixel, (cam, row, col)) in product(range(5), enumerate(PIXELS)):
        geom = (env + cam + row + col) % 3 if env else -1
        mat = (geom + frame + env) % 3 if env else -1
        blocker = (cam + col + frame + env) % 2
        expected_matid[env, pixel] = mat
        reference['shadow_geomid'][env, pixel] = geom
        for light in range(2):
            reference['shadow_ray_geomid'][env, pixel, light] = 3 if env and light == blocker else -1
            reference['shadow_visibility'][env, pixel, light] = env and light != blocker
        reference['raster_uv'][env, pixel] = [col / 4, row / 8] if env else 0
        reference['shadow_rgb'][env, pixel] = [env * 100 + cam, mat + 1, row * 10 + col] if env else 0
    result = {name: np.empty_like(array) for name, array in reference.items()}
    for launch, ids in enumerate(groups):
        materials = np.full((4, 4), -99, np.int32)
        colors = np.full((4, 3, 4), np.nan, np.float32)
        for local, env in enumerate(ids):
            materials[local] = [*np.roll([0, 1, 2], -frame - env), -1]
            for slot in range(3):
                colors[local, slot] = [env, slot, frame, 1]
        for name, array in reference.items():
            source = np.full((4, *array.shape[1:]), True if array.dtype == bool else -99, array.dtype)
            source[:len(ids)] = array[list(ids)]
            for env, cam in product(ids, range(3)):
                address = layout.image(name, env, cam)
                assert address.shard == launch
                result[name].flat[address.global_span] = source.flat[address.local_span]
        for env in ids:
            for pixel, geom in enumerate(result['shadow_geomid'][env]):
                mat = layout.material(env, geom, local_geom_matid=materials)
                assert mat == expected_matid[env, pixel]
                if mat != -1:
                    address = layout.table('mat_rgba', env, mat)
                    np.testing.assert_array_equal(colors.flat[address.local_span], [env, mat, frame, 1])
                    check(layout.table('mat_texid', env, mat, 1), launch,
                          (ids.index(env) * 3 + mat) * 10 + 1, (env * 3 + mat) * 10 + 1, 1)
    for name in reference:
        np.testing.assert_array_equal(result[name], reference[name])


def test_shared_and_dynamic(model):
    layout = build(model, 3, (Shard(9, 4, (1, 2, 0)),))
    for row, env in enumerate((1, 2, 0)):
        assert [layout.material(env, geom) for geom in (-1, 0, 1, 2, 3)] == [-1, 2, 0, -1, 1]
        for name, count, size in [('cam_xmat', 3, 9), ('cam_xpos', 3, 3), ('light_xpos', 2, 3),
                                  ('light_xdir', 2, 3), ('geom_xmat', 4, 9)]:
            for slot in range(count):
                check(layout.table(name, env, slot), 0, (row * count + slot) * size, (env * count + slot) * size, size)
        for name, slot, size in [('mat_rgba', 2, 4), ('geom_matid', 3, 1), ('cam_resolution', 1, 2),
                                 ('light_diffuse', 1, 3), ('mat_texid', 2, 10)]:
            check(layout.table(name, env, slot), None, slot * size, slot * size, size)
        check(layout.table('tex_data', env), None, 0, 0, 0)


def test_shadow_declaration():
    loaded = loader.put_model(scene(((3, 2), (3, 2))))
    model = step_extension.with_extensions(loaded, step_shadow.SHADOW)
    layout = build(model, 2, (Shard(1, 128, (1, 0)),))
    for name, size in zip(step_shadow.SHADOW.binding.writes, (2, 2, 1, 3, 3), strict=True):
        check(layout.image(name, 0, 1), 0, 18 * size, 6 * size, 6 * size)


def test_empty_scene():
    empty = mujoco.MjModel.from_xml_string('<mujoco><worldbody><camera resolution="2 1"/></worldbody></mujoco>')
    layout = build(empty, 1, (Shard(0, 128, (0,)),))
    assert layout.material(0, -1) == -1
    check(layout.image('shadow_visibility', 0, 0), 0, 0, 0, 0)
    check(layout.image('raster_rgb', 0, 0), 0, 0, 0, 6)
    with pytest.raises(ValueError):
        layout.image('shadow_visibility', 0, 0, 0, 0, 0)


def test_shared_texture_without_cameras():
    source = mujoco.MjModel.from_xml_string('''<mujoco><asset>
        <texture name="tile" type="2d" builtin="checker" width="3" height="2"/>
        <material name="surface" texture="tile"/></asset>
        <worldbody><geom size=".1" material="surface"/></worldbody></mujoco>''')
    layout = build(source, 2, (Shard(3, 1, (1,)), Shard(7, 1, (0,))), dynamic_tables=('mat_texid',))
    assert layout.pixels == 0
    for env in range(2):
        check(layout.table('tex_data', env), None, 0, 0, 18)
        check(layout.table('mat_texid', env, 0, 1), 1 - env, 1, env * 10 + 1, 1)
        with pytest.raises(ValueError):
            layout.frame(env, 0)


def test_bad_resolution():
    source = scene()
    source.cam_resolution[1, 0] = 0
    with pytest.raises(ValueError, match='cam_resolution'):
        build(source, 1, (Shard(0, 1, (0,)),))


@pytest.mark.parametrize('ids,width', [((0, 0), 2), ((0,), 2), ((1, 0), 1), ((0, -1), 2), ((0, 2), 2)])
def test_bad_partition(model, ids, width):
    with pytest.raises(ValueError):
        build(model, 2, (Shard(0, width, ids),))


@pytest.mark.parametrize('indices', [(0, 3), (0, 0, 2), (0, 1, 0, 2), (0, 0, 0, 0, 2), (-1, 0), (0, False)])
def test_bad_image_index(model, indices):
    layout = build(model, 1, (Shard(0, 128, (0,)),))
    with pytest.raises(ValueError):
        layout.image('shadow_visibility', *indices)


def test_overrides(model):
    shards = (Shard(1, 2, (0,)),)
    with pytest.raises(ValueError):
        build(model, 1, shards, dynamic_tables=('tex_data',))
    layout = build(model, 1, shards, dynamic_tables=('geom_matid',))
    assert 'geom_matid' not in layout.shared and 'tex_data' not in layout.dynamic
    table = np.array([[1, -1, 0, 3], [-99] * 4], np.int32)
    assert layout.material(0, 0, local_geom_matid=table) == 1
    table[0, 0] = 2
    assert layout.material(0, 0, local_geom_matid=table) == 2
    for geom, values in [(3, table), (4, table), (-2, table), (0, None), (0, table[:1]), (0, table.astype(float))]:
        with pytest.raises(ValueError):
            layout.material(0, geom, local_geom_matid=values)
