"""Check source boundaries and oriented area without prescribing diagonals."""

from collections import Counter

import numpy as np
import pytest

from neuron_sim.io.usd_geometry.usd_mesh_topology import parse_usd_mesh_topology

HEADER = '#usda 1.0\n'
SQUARE = [(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)]
NOTCH = SQUARE[:3] + [(3, 4, 0), (3, 1, 0), (1, 1, 0), (1, 4, 0), SQUARE[3]]


def _mesh(points, faces, orientation=None):
    token = '' if orientation is None else f'uniform token orientation = "{orientation}";'
    return f'''def Mesh "Panel" {{
        int[] faceVertexIndices = {[index for face in faces for index in face]}
        {token}
        point3f[] points = {points}
        uniform int[] faceVertexCounts = {[len(face) for face in faces]}
    }}'''


def _edges(loop):
    return zip(loop, loop[1:] + loop[:1], strict=True)


def _check(mesh, points, faces, orientation=None):
    reference = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    assert mesh.points.dtype == np.float32
    np.testing.assert_array_equal(mesh.points, reference)
    assert mesh.orientation == (orientation or 'rightHanded')
    assert mesh.triangles.dtype == mesh.triangle_to_face.dtype == np.int32
    assert mesh.face_vertex_counts.dtype == mesh.face_vertex_indices.dtype == np.int32
    np.testing.assert_array_equal(mesh.face_vertex_counts, list(map(len, faces)))
    np.testing.assert_array_equal(mesh.face_vertex_indices, [index for face in faces for index in face])
    sources = [number for number, face in enumerate(faces) for _ in range(len(face) - 2)]
    np.testing.assert_array_equal(mesh.triangle_to_face, sources)
    assert mesh.triangles.shape == (len(sources), 3)
    coords = reference.astype(np.float64)
    for number, face in enumerate(faces):
        loop = face[::-1] if orientation == 'leftHanded' else face
        boundary = Counter(_edges(loop))
        area = sum(np.cross(coords[start], coords[end]) for start, end in boundary)
        total = np.zeros(3)
        edges = Counter()
        for triangle in mesh.triangles[mesh.triangle_to_face == number].tolist():
            assert set(triangle) <= set(face)
            start, tip, end = coords[triangle]
            normal = np.cross(tip - start, end - start)
            assert normal @ area > 0
            total += normal
            edges.update(_edges(triangle))
        np.testing.assert_array_equal(total, area)
        for start, end in boundary:
            assert edges.pop((start, end)) == 1
            assert not edges[end, start]
        assert len(edges) == 2 * (len(face) - 3)
        assert all(count == edges[end, start] == 1 for (start, end), count in edges.items())


@pytest.mark.parametrize('orientation', [None, 'rightHanded', 'leftHanded'])
@pytest.mark.parametrize('reverse', [False, True])
def test_mixed_faces(orientation, reverse):
    faces = [[6, 5, 7], [0, 1, 4, 5], list(range(8)), [1, 2, 3]]
    if reverse:
        faces = [face[::-1] for face in faces]
    mesh, = parse_usd_mesh_topology(HEADER + _mesh(NOTCH, faces, orientation))
    _check(mesh, NOTCH, faces, orientation)


@pytest.mark.parametrize('axis', [0, 1, 2])
@pytest.mark.parametrize('scale', [2.0**-70, 1, 2.0**70])
def test_oblique_concave_polygon(axis, scale):
    points = []
    for horizontal, vertical, _ in NOTCH:
        point = [horizontal * scale, vertical * scale, (7 + 2 * horizontal - vertical) * scale]
        points.append(tuple(point[axis:] + point[:axis]))
    faces = [[3, 4, 5, 6, 7, 0, 1, 2]]
    mesh, = parse_usd_mesh_topology(HEADER + _mesh(points, faces))
    _check(mesh, points, faces)


def test_large_constant_offset_does_not_collapse_face():
    points = [(horizontal, vertical, 1e30) for horizontal, vertical, _ in SQUARE]
    faces = [[0, 1, 2, 3]]
    mesh, = parse_usd_mesh_topology(HEADER + _mesh(points, faces))
    _check(mesh, points, faces)


def test_collinear_boundary_vertex_is_retained():
    points = SQUARE + [(1, 0, 0)]
    faces = [[0, 4, 1, 2, 3]]
    mesh, = parse_usd_mesh_topology(HEADER + _mesh(points, faces))
    _check(mesh, points, faces)


@pytest.mark.parametrize('points', [[], SQUARE])
def test_empty_topology(points):
    mesh, = parse_usd_mesh_topology(HEADER + _mesh(points, []))
    _check(mesh, points, [])


def test_local_mesh_isolation_and_order():
    outer = _mesh(NOTCH, [list(range(8))], 'leftHanded')
    inner = _mesh(SQUARE, [[2, 3, 0]])
    source = f'def Xform "Root" {{ {outer[:-1]} {inner} }} def Scope "B" {{ {inner} }} }}'
    first, second, third = parse_usd_mesh_topology(HEADER + source)
    assert [mesh.path for mesh in (first, second, third)] == ['/Root/Panel', '/Root/Panel/Panel', '/Root/B/Panel']
    assert first.name == second.name == third.name == 'Panel'
    _check(first, NOTCH, [list(range(8))], 'leftHanded')
    _check(second, SQUARE, [[2, 3, 0]])
    second.points[:] = second.triangles[:] = second.triangle_to_face[:] = 7
    second.face_vertex_counts[:] = second.face_vertex_indices[:] = 7
    _check(third, SQUARE, [[2, 3, 0]])


@pytest.mark.parametrize('face', [[], [1], [1, 2], [-1, 1, 2], [0, 1, 4], [0, 1, 2**40], [0, 1, 1], [0, 2, 1, 3]])
def test_bad_later_face_or_mesh_rejects_whole_input(face):
    valid = _mesh(NOTCH, [list(range(8))])
    invalid = _mesh(SQUARE, [[0, 1, 2], face]).replace('Panel', 'Bad')
    with pytest.raises(ValueError, match='/Bad'):
        parse_usd_mesh_topology(HEADER + valid + invalid)


@pytest.mark.parametrize(('extra', 'face', 'reason'), [
    ((0, 0, 0), [0, 1, 2, 4, 3], 'repeated'),
    ((1, 0, 0), [0, 1, 4], 'zero area'),
    ((1, 0, 0), [0, 1, 4, 3], 'overlapping'),
    ((1, 0, 0), [0, 1, 2, 4, 3], 'self-intersecting'),
    ((5, 3, 0), [0, 4, 3, 1], 'self-intersecting'),
    ((0, 4, 1), [0, 1, 2, 4], 'non-planar'),
])
def test_invalid_geometry(extra, face, reason):
    with pytest.raises(ValueError, match=f'/Panel face 0: {reason}'):
        parse_usd_mesh_topology(HEADER + _mesh([*SQUARE, extra], [face]))


@pytest.mark.parametrize(('old', 'new'), [
    ('[3]', '[-1]'), ('[3]', '[4]'), ('[3]', '[]'), ('[3]', '[3.0]'),
    ('0, 1, 2', '0, 1.0, 2'), ('0, 1, 2', '0, 1, 2, 3'),
    ('(0, 0, 0)', '(1e50, 0, 0)'), ('(0, 0, 0)', '(nan, 0, 0)'),
    ('rightHanded', 'unknown'), ('uniform token', 'token orientation = "leftHanded" token'),
    ('uniform int[] faceVertexCounts = [3]', ''), ('}', ''), ('}', '}}'),
])
def test_malformed_properties(old, new):
    source = _mesh(SQUARE, [[0, 1, 2]], 'rightHanded')
    assert old in source
    with pytest.raises(ValueError):
        parse_usd_mesh_topology(HEADER + source.replace(old, new))
