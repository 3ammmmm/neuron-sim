# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/mesh_test.py (MuJoCo 4.1.0).
# Changes: compiled hulls and batch checks.
"""Convex hull, padded batch and height-field tables of the collision geometry.
"""

from dataclasses import replace

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim
from neuron_sim.contact.core import mesh
from neuron_sim.contact.core.mesh import _convex_hull_2d, make_convex
from neuron_sim.runtime.loader import put_model


@pytest.fixture(scope='module')
def scene():
    source = mujoco.MjModel.from_xml_path(str(neuron_sim.asset('convex/convex.xml')))
    return source, put_model(source)


def compile_xml(contents):
    return put_model(mujoco.MjModel.from_xml_string(f'<mujoco>{contents}</mujoco>'))


def test_pyramid(scene):
    source, model = scene
    tables = make_convex(model)
    hull = tables.hulls[tables.geom_convex[source.geom('pyramid').id]]
    expected = np.array([[-1, 2, 2], [-1, -2, -2], [-1, -2, 2], [-1, 2, -2], [3, 0, 0]]) / 10
    ids = np.linalg.norm(hull.vert[:, None] - expected, axis=2).argmin(axis=1)
    assert_allclose(hull.vert, expected[ids])
    normals = {(0, 2, 4): [1, 0, 2], (0, 3, 4): [1, 2, 0], (1, 2, 4): [1, -2, 0],
               (1, 3, 4): [1, 0, -2], (0, 1, 2, 3): [-1, 0, 0]}
    keys = [tuple(sorted(ids[face[:count]])) for face, count in zip(hull.face, hull.face_nvert, strict=True)]
    assert sorted(keys) == sorted(normals)
    expected_normals = np.array([normals[key] / np.linalg.norm(normals[key]) for key in keys])
    assert_allclose(hull.face_normal, expected_normals)
    edges = [tuple(sorted(pair)) for pair in ids[hull.edge]]
    assert sorted(edges) == [(0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 4), (3, 4)]
    for pair, normals_at_edge in zip(edges, hull.edge_face_normal, strict=True):
        assert_allclose(normals_at_edge, expected_normals[[set(pair) <= set(key) for key in keys]])


@pytest.mark.parametrize(('points', 'normal'), [
    ([[-.04634297, -.06652775, .05853534], [-.01877651, -.08309858, -.05236476], [.02362804, -.08010745, .05499557],
      [.04066505, -.09034877, -.01354446], [-.07255043, -.06837638, -.00781699]], [-.18467607, -.97768016, .10018111]),
    ([[.08607829, -.03881998, -.03291714], [-.01877651, -.08309858, -.05236476], [.05470364, .00027677, -.08371042],
      [-.01010019, -.02708892, -.0957297], [.04066505, -.09034877, -.01354446]], [.3839915, -.60171936, -.70034587]),
])
def test_convex_hull_2d(points, normal):
    points = np.array(points)
    polygon = points[_convex_hull_2d(points, normal)]
    cross = np.cross(polygon[1] - polygon[0], polygon[2] - polygon[0])
    np.testing.assert_array_almost_equal(cross / np.linalg.norm(cross), normal)


def test_convex_hull_2d_collinear():
    points = np.array([[0, 1, 0], [0, 0, 0], [1, 1, 0], [0, 2, 0], [2, 2, 0], [2, 0, 0], [0, 0, 0]])
    order = _convex_hull_2d(points, [0, 0, 1])
    assert_array_equal(points[order], points[[1, 5, 4, 3]])


@pytest.mark.parametrize(('scale', 'dtype'), [(1, np.float64), (1e-12, np.float32), (1e10, np.float32)])
def test_box(scale, dtype):
    model = compile_xml(f'<worldbody><geom type="box" size="{scale} {2 * scale} {3 * scale}"/></worldbody>').cast(dtype)
    hull = make_convex(model).hulls[0]
    corners = np.array([[-1, -2, -3], [-1, -2, 3], [-1, 2, -3], [-1, 2, 3],
                        [1, -2, -3], [1, -2, 3], [1, 2, -3], [1, 2, 3]])
    assert_array_equal(hull.vert, (corners * scale).astype(dtype))
    assert_array_equal(hull.face, [[0, 4, 5, 1], [0, 2, 6, 4], [6, 7, 5, 4], [2, 3, 7, 6], [1, 5, 7, 3], [0, 1, 3, 2]])
    normals = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0]])
    assert_array_equal(hull.face_nvert, [4] * 6)
    assert_array_equal(hull.face_normal, normals)
    assert_array_equal(hull.edge, [[0, 1], [0, 4], [4, 5], [1, 5], [0, 2], [2, 6], [4, 6], [6, 7],
                                  [5, 7], [2, 3], [3, 7], [1, 3]])
    adjacent = [[0, 5], [0, 1], [0, 2], [0, 4], [1, 5], [1, 3], [1, 2], [2, 3], [2, 4], [3, 5], [3, 4], [4, 5]]
    assert_array_equal(hull.edge_face_normal, normals[adjacent])


def test_dodecahedron(scene):
    source, model = scene
    tables = make_convex(model)
    hull = tables.hulls[tables.mesh_convex[source.mesh('dodecahedron').id]]
    assert hull.vert.shape == (20, 3)
    assert hull.face.shape == (12, 5)
    assert_array_equal(hull.face_nvert, [5] * 12)
    assert hull.edge.shape == (30, 2)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_face_normal_precision(dtype):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 3]], dtype=dtype)
    normal = mesh._get_face_norm(vertices, [[0, 1, 2]])
    expected = np.array([[0, -3, 1]], dtype=dtype) / np.sqrt(dtype(10))
    assert_array_equal(normal, expected, strict=True)


def test_large_float32_mesh():
    model = compile_xml('<asset><mesh name="cube" scale="1e10 1e10 1e10" '
                        'vertex="-1 -1 -1  -1 -1 1  -1 1 -1  -1 1 1  1 -1 -1  1 -1 1  1 1 -1  1 1 1"/></asset>'
                        '<worldbody><geom type="mesh" mesh="cube"/></worldbody>').cast(np.float32)
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        hull = make_convex(model).hulls[0]
    assert_array_equal(hull.face_nvert, [4] * 6)
    assert_array_equal(np.sort(hull.vert, axis=0), np.sort(model.mesh_vert, axis=0))
    assert_allclose(np.linalg.norm(hull.face_normal, axis=1), 1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_coplanar_precision(scene, dtype, monkeypatch):
    source, _ = scene
    model = put_model(source).cast(dtype)
    facet_widths = []

    def check_projection(points, normal):
        assert points.dtype == normal.dtype == dtype
        polygon = _convex_hull_2d(points, normal)
        facet_widths.append(len(polygon))
        return polygon

    monkeypatch.setattr(mesh, '_convex_hull_2d', check_projection)
    tables = make_convex(model)
    assert sorted(facet_widths) == [4] + [5] * 12
    dodecahedron = tables.hulls[tables.mesh_convex[source.mesh('dodecahedron').id]]
    assert_array_equal(dodecahedron.face_nvert, [5] * 12)


def test_support_planes_and_edges(scene):
    for hull in make_convex(scene[1]).hulls:
        incidence = {}
        for face, normal, count in zip(hull.face, hull.face_normal, hull.face_nvert, strict=True):
            polygon = hull.vert[face[:count]]
            differences = np.roll(polygon, -1, axis=0) - polygon
            assert np.all(np.cross(differences, np.roll(differences, -1, axis=0)) @ normal > 0)
            assert_allclose((polygon - polygon[0]) @ normal, 0, atol=np.finfo(np.float32).eps)
            assert np.max((hull.vert - polygon[0]) @ normal) < np.finfo(np.float32).eps
            for first, second in zip(face[:count], np.roll(face[:count], 1), strict=True):
                key = tuple(sorted((first, second)))
                incidence[key] = incidence.get(key, 0) + 1
        assert incidence == dict.fromkeys(map(tuple, hull.edge), 2)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_packing(scene, dtype):
    model = scene[1].cast(dtype)
    tables = make_convex(model)
    assert make_convex(model) is tables
    batch = tables.padded
    assert batch.vert.dtype == batch.face_normal.dtype == batch.edge_face_normal.dtype == dtype
    assert batch.vert.shape == (4, 20, 3) and batch.face.shape == (4, 12, 5) and batch.edge.shape == (4, 30, 2)
    for row, hull in enumerate(tables.hulls):
        for mask, names in [(batch.vert_mask, ['vert']), (batch.face_mask, ['face', 'face_nvert', 'face_normal']),
                            (batch.edge_mask, ['edge', 'edge_face_normal'])]:
            for name in names:
                expected = getattr(hull, name)
                assert not expected.flags.writeable
                actual = getattr(batch, name)[row, mask[row]]
                if name == 'face':
                    for face, count in zip(actual, hull.face_nvert, strict=True):
                        assert np.all(face[count:] == face[count - 1])
                    actual = actual[:, :expected.shape[1]]
                assert_array_equal(actual, expected)
        assert np.all(batch.vert[row, ~batch.vert_mask[row]] == hull.vert[-1])


def test_rectangular_hfields():
    model = compile_xml('<asset><hfield name="a" nrow="2" ncol="2" size="1 1 1 1" elevation="1 0 1 0"/>'
                        '<hfield name="b" nrow="2" ncol="3" size="2 3 4 5" elevation="0 1 2 3 4 5"/></asset>')
    tables = make_convex(model)
    assert tables.padded.vert.shape == (0, 0, 3)
    assert_array_equal(tables.hfields[1].hfield_data, model.hfield_data[4:].reshape(2, 3))
    assert_array_equal(tables.hfields[1].hfield_size, [2, 3, 4, 5])


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_non_finite_hfield_heights_are_refused(bad):
    """A NaN or Inf height is refused with the asset, row and column instead of silently losing contacts."""
    source = mujoco.MjModel.from_xml_string(
        '<mujoco><asset><hfield name="a" nrow="2" ncol="2" size="1 1 1 1" elevation="1 0 1 0"/>'
        '<hfield name="b" nrow="2" ncol="3" size="2 3 4 5" elevation="0 1 2 3 4 5"/></asset></mujoco>')
    clean = put_model(source)
    arrays = dict(clean.arrays)
    heights = np.array(arrays['hfield_data'])
    heights[4 + 1 * 3 + 2] = bad
    arrays['hfield_data'] = heights
    model = replace(clean, arrays=arrays)
    with pytest.raises(ValueError, match=r"hfield 'b' \(1\) .* at row 1, column 2"):
        mesh.check_hfield_heights(model)
    with pytest.raises(ValueError, match='finite'):
        make_convex(model)
    # A compiled model with such a height is refused when the Sim is made.
    source.hfield_data[4 + 1 * 3 + 2] = bad
    with pytest.raises(ValueError, match='at row 1, column 2'):
        mesh.check_hfield_heights(source)
    with pytest.raises(ValueError, match='height fields must be finite'):
        put_model(source)
    with pytest.raises(ValueError, match='height fields must be finite'):
        neuron_sim.Sim(source)


def test_uses_hull_not_render_triangles():
    model = compile_xml('<asset><mesh name="dent" vertex="0 0 0  1 0 0  0 1 0  0 0 1  .2 .2 .2" '
                        'face="0 2 1  0 1 3  0 3 2  1 2 4  2 3 4  3 1 4"/></asset>'
                        '<worldbody><geom type="mesh" mesh="dent"/><geom type="mesh" mesh="dent"/></worldbody>')
    tables = make_convex(model)
    assert model.mesh_facenum[0] == 6
    assert tables.hulls[0].face.shape == (4, 3) and len(tables.hulls[0].vert) == 4
    assert_array_equal(tables.geom_convex, [0, 0])


@pytest.mark.parametrize('count', [20, 21])
@pytest.mark.parametrize('rotated', [False, True])
def test_face_limit(count, rotated):
    angles = np.arange(count) * (2 * np.pi / count)
    points = np.vstack([np.column_stack((np.cos(angles), np.sin(angles), np.zeros(count))), [.1, .1, 1]])
    if rotated:
        points = points @ np.linalg.qr(np.random.default_rng(9).normal(size=(3, 3)))[0]
    vertices = ' '.join(map(str, points.ravel()))
    model = compile_xml(f'<asset><mesh name="wide_facet" vertex="{vertices}"/></asset>'
                        '<worldbody><geom type="mesh" mesh="wide_facet"/></worldbody>')
    if count == 20:
        assert max(make_convex(model).hulls[0].face_nvert) == count
    else:
        with pytest.raises(ValueError, match='wide_facet.*21.*20'):
            make_convex(model)
