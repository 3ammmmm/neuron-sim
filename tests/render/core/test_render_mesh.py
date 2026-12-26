from collections import Counter
from dataclasses import FrozenInstanceError, fields, replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing


@pytest.fixture
def make_render_mesh():
    from neuron_sim.render.core import render_mesh

    return render_mesh.make_render_mesh


def scene(world='', asset=''):
    source = mujoco.MjModel.from_xml_string(
        f'<mujoco><asset>{asset}</asset><worldbody>{world}</worldbody></mujoco>')
    return loader.put_model(source)


def assert_roundoff(actual, expected, dtype):
    np.testing.assert_allclose(actual, expected, rtol=8 * np.finfo(dtype).eps, atol=8 * np.finfo(dtype).eps)


def test_public_default_and_cache(make_render_mesh):
    from neuron_sim.runtime.layout_render import RENDER_SEGMENTS

    assert RENDER_SEGMENTS == 16
    model = scene('<geom size=".7"/>')
    default = make_render_mesh(model)
    explicit = make_render_mesh(model, 16)
    assert default is explicit is make_render_mesh(model, np.int32(16))
    for field in fields(default):
        np.testing.assert_array_equal(getattr(default, field.name), getattr(explicit, field.name), strict=True)
    coarse = make_render_mesh(model, 8)
    assert coarse is make_render_mesh(model, 8) and coarse is not default
    assert coarse.ntri == 2 * 8 * (4 - 1)
    assert default.ntri == 2 * 16 * (8 - 1)
    other = scene('<geom size="1.4"/>')
    assert make_render_mesh(other) is not default
    assert_roundoff(make_render_mesh(other).tri_vert, 2 * default.tri_vert, model.dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_frozen_and_model_unchanged(make_render_mesh, dtype):
    model = scene('<geom type="capsule" size=".7 1.2"/>').cast(dtype)
    before = {name: array.copy() for name, array in model.arrays.items()}
    table = make_render_mesh(model)
    with pytest.raises(FrozenInstanceError):
        table.tri_vert = np.empty(0)
    for field in fields(table):
        array = getattr(table, field.name)
        assert not array.flags.writeable
        assert array.dtype == (dtype if field.name in ('tri_vert', 'tri_normal', 'tri_rgb') else np.int32)
        if array.size:
            with pytest.raises(ValueError):
                array.flat[0] = 0
    for name, array in model.arrays.items():
        np.testing.assert_array_equal(array, before[name], strict=True)


@pytest.mark.parametrize('segments', [8, 16])
def test_counts_ranges_colors_and_local_frame(make_render_mesh, segments):
    kinds = [('box', '1 2 3', 12), ('plane', '2 3 .1', 2),
             ('sphere', '.7', 2 * segments * (segments // 2 - 1)),
             ('ellipsoid', '.4 .7 1.2', 2 * segments * (segments // 2 - 1)),
             ('capsule', '.7 1.2', segments * segments), ('cylinder', '.7 1.2', 4 * segments)]
    world = ''.join(f'<geom type="{kind}" size="{size}" pos="10 20 30" euler="20 30 40" '
                    f'rgba="{index / 8} .3 .6 .5"/>' for index, (kind, size, _) in enumerate(kinds))
    model = scene(world)
    table = make_render_mesh(model, segments)
    expected_num = np.array([count for _, _, count in kinds], dtype=np.int32)
    np.testing.assert_array_equal(table.geom_trinum, expected_num, strict=True)
    np.testing.assert_array_equal(table.geom_triadr, np.r_[0, np.cumsum(expected_num)[:-1]])
    assert table.tri_vert.shape == (sum(expected_num), 3, 3)
    assert table.tri_normal.shape == table.tri_rgb.shape == (table.ntri, 3)
    for geomid, (start, count) in enumerate(zip(table.geom_triadr, table.geom_trinum, strict=True)):
        stop = start + count
        np.testing.assert_array_equal(table.tri_geom[start:stop], np.full(count, geomid, dtype=np.int32))
        np.testing.assert_array_equal(table.tri_rgb[start:stop], np.tile(model.geom_rgba[geomid, :3], (count, 1)))
    assert np.max(np.abs(table.tri_vert)) <= 3
    plane = table.tri_vert[12:14]
    np.testing.assert_array_equal(plane[:, :, 2], 0)
    np.testing.assert_array_equal(table.tri_normal[12:14], [[0, 0, 1], [0, 0, 1]])
    corners = np.unique(plane.reshape(-1, 3), axis=0)
    np.testing.assert_array_equal(corners, [[-2, -3, 0], [-2, 3, 0], [2, -3, 0], [2, 3, 0]])


@pytest.mark.parametrize('kind,size', [('box', '1 2 3'), ('sphere', '.7'), ('ellipsoid', '.4 .7 1.2'),
                                      ('capsule', '.7 1.2'), ('cylinder', '.7 1.2')])
@pytest.mark.parametrize('segments', [4, 6, 8, 16])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_closed_convex_winding_and_surface(make_render_mesh, kind, size, segments, dtype):
    model = scene(f'<geom type="{kind}" size="{size}"/>').cast(dtype)
    table = make_render_mesh(model, segments)
    triangles = table.tri_vert
    area = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(area, axis=1)
    assert np.all(length > 0)
    assert_roundoff(table.tri_normal, area / length[:, None], dtype)
    assert np.all(np.sum(table.tri_normal * triangles.mean(axis=1), axis=1) > 0)
    vertices, inverse = np.unique(triangles.reshape(-1, 3), return_inverse=True, axis=0)
    faces = inverse.reshape(-1, 3)
    edges = Counter(tuple(sorted((int(face[index]), int(face[(index + 1) % 3]))))
                    for face in faces for index in range(3))
    assert set(edges.values()) == {2}
    assert len(vertices) - len(edges) + len(faces) == 2
    directed = Counter((int(face[index]), int(face[(index + 1) % 3])) for face in faces for index in range(3))
    assert all(directed[end, start] == count == 1 for (start, end), count in directed.items())
    sizes = model.geom_size[0]
    if kind == 'sphere':
        assert_roundoff(np.linalg.norm(vertices, axis=1), sizes[0], dtype)
    elif kind == 'ellipsoid':
        assert_roundoff(np.linalg.norm(vertices / sizes, axis=1), 1, dtype)
    elif kind == 'capsule':
        offset = vertices.copy()
        offset[:, 2] -= np.clip(offset[:, 2], -sizes[1], sizes[1])
        assert_roundoff(np.linalg.norm(offset, axis=1), sizes[0], dtype)
    elif kind == 'cylinder':
        radius = np.linalg.norm(vertices[:, :2], axis=1)
        assert np.all((radius == 0) | (np.abs(radius - sizes[0]) <= 8 * np.finfo(dtype).eps))
        np.testing.assert_array_equal(np.abs(vertices[:, 2]), np.full(len(vertices), sizes[1], dtype=dtype))
    else:
        np.testing.assert_array_equal(np.abs(vertices), np.broadcast_to(sizes, vertices.shape))


def test_sphere_centroid_error_quadratic(make_render_mesh):
    model = scene('<geom size=".7"/>')
    errors = []
    for segments in (8, 16):
        table = make_render_mesh(model, segments)
        errors.append(np.max(.7 - np.linalg.norm(table.tri_vert.mean(axis=1), axis=1)))
    assert .23 < errors[1] / errors[0] < .27


def test_visibility_and_infinite_planes(make_render_mesh):
    model = scene('''<geom type="plane" size="0 0 .1"/>
        <geom type="box" size="1 2 3" rgba="1 0 0 0"/>
        <geom type="sphere" size=".7" rgba=".2 .3 .4 0" material="m" group="5"/>
        <geom type="plane" size="0 0 .1" rgba="1 1 1 0"/>
        <geom type="plane" size="2 3 .1" rgba="1 1 1 0" material="m"/>
        <body><geom type="box" size="1 2 3" group="4"/></body>''',
                  '<material name="m" rgba=".8 .9 1 0"/>')
    table = make_render_mesh(model)
    np.testing.assert_array_equal(table.plane_geom, [0])
    np.testing.assert_array_equal(table.geom_triadr, [0, 0, 0, 224, 224, 226])
    np.testing.assert_array_equal(table.geom_trinum, [0, 0, 224, 0, 2, 12])
    np.testing.assert_array_equal(np.unique(table.tri_geom), [2, 4, 5])
    np.testing.assert_array_equal(table.tri_rgb[:224], np.tile(model.geom_rgba[2, :3], (224, 1)))


@pytest.mark.parametrize('world,plane_ids,ngeom', [('', [], 0),
    ('<geom size="1" rgba="1 1 1 0"/>', [], 1), ('<geom type="plane" size="0 0 1"/>', [0], 1)])
def test_empty_tables(make_render_mesh, world, plane_ids, ngeom):
    table = make_render_mesh(scene(world))
    assert table.ntri == 0
    assert table.tri_vert.shape == (0, 3, 3)
    assert table.tri_rgb.shape == table.tri_normal.shape == (0, 3)
    assert table.tri_geom.shape == (0,)
    np.testing.assert_array_equal(table.geom_triadr, np.zeros(ngeom, dtype=np.int32))
    np.testing.assert_array_equal(table.geom_trinum, np.zeros(ngeom, dtype=np.int32))
    np.testing.assert_array_equal(table.plane_geom, plane_ids)


def test_raw_mesh_faces_and_offsets(make_render_mesh):
    model = scene('''<geom type="mesh" mesh="a" pos="10 20 30" euler="20 30 40"/>
        <geom type="mesh" mesh="b"/><geom type="mesh" mesh="a"/>''', '''
        <mesh name="a" vertex="0 0 0  1 0 0  0 2 0  0 0 3" scale="2 3 4"
            face="0 2 1  0 1 3  0 3 2  1 2 3"/>
        <mesh name="b" vertex="-1 -1 -1  1 -1 -1  1 1 -1  -1 1 -1
            -1 -1 1  1 -1 1  1 1 1  -1 1 1"/>''')
    table = make_render_mesh(model)
    for geomid in range(model.ngeom):
        meshid = model.geom_dataid[geomid]
        start = model.mesh_faceadr[meshid]
        stop = start + model.mesh_facenum[meshid]
        expected = model.mesh_vert[model.mesh_vertadr[meshid] + model.mesh_face[start:stop]]
        adr, num = table.geom_triadr[geomid], table.geom_trinum[geomid]
        np.testing.assert_array_equal(table.tri_vert[adr:adr + num], expected, strict=True)
    assert table.ntri == 4 + 12 + 4


@pytest.mark.parametrize('camera', ['', '<camera/>'])
def test_hfield_requires_camera(make_render_mesh, camera):
    model = scene(f'{camera}<geom type="hfield" hfield="h"/>',
                  '<hfield name="h" nrow="2" ncol="2" size="1 1 .2 .1"/>')
    if camera:
        assert make_render_mesh(model).ntri == 12
    else:
        with pytest.raises(NotImplementedError, match='hfield|HFIELD'):
            make_render_mesh(model)


def test_hfield_mesh_on_every_model_instance(make_render_mesh):
    """A cast or a copy of the loaded Model (as attaching step items makes) still gets the terrain table."""
    from neuron_sim.render.core.batch_camera.static import prepare_terrain

    model = scene('<camera/><geom type="hfield" hfield="h"/><geom type="box" size=".1 .1 .1" pos="0 0 1"/>',
                  '<hfield name="h" nrow="2" ncol="2" size="1 1 .2 .1"/>')
    loaded = make_render_mesh(model)
    for other in (replace(model), model.cast(np.float64), model.cast(np.float32)):
        table = make_render_mesh(other)
        assert table is prepare_terrain(other) is make_render_mesh(other)
        assert table.geom_trinum[0] == 12 and table.ntri == loaded.ntri
        np.testing.assert_array_equal(table.tri_geom, loaded.tri_geom)
        assert_roundoff(table.tri_vert, loaded.tri_vert, np.float32)
    with pytest.raises(NotImplementedError, match='hfield'):
        make_render_mesh(replace(model), 8)


def test_camera_ignores_unused_hfield(make_render_mesh):
    model = scene('<camera/><geom size="1"/>', '<hfield name="h" nrow="2" ncol="2" size="1 1 .2 .1"/>')
    assert make_render_mesh(model).ntri == 224


@pytest.mark.parametrize('segments', [0, -2, 2, 5, 8., True, np.bool_(False), '16'])
def test_invalid_density(make_render_mesh, segments):
    with pytest.raises(ValueError, match='segments'):
        make_render_mesh(scene(), segments)


@pytest.mark.parametrize('name,index,expected', [('humanoid', 0, 16 * 256 + 3 * 224),
    ('boxstack', 0, 2 + 4 * 12), ('boxstack', 1, 2 + 4 * 12), ('convex', 0, 2 + 12 + 4 + 36 + 6)])
def test_public_model_counts(make_render_mesh, name, index, expected):
    table = make_render_mesh(loader.put_model(testing.model(name, index)))
    assert table.ntri == expected
    assert table.geom_trinum.sum() == expected
    assert len(table.plane_geom) == (1 if name == 'humanoid' else 0)
