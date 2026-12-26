from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.io.usd_geometry.usd_regular_terrain import import_regular_terrain
from neuron_sim.io.usd_geometry.usda_mesh import UsdaMesh, parse_usda_meshes
from neuron_sim.contact.core.mesh import HField


def _mesh(grid):
    rows, cols = grid.shape[:2]
    faces = []
    for row in range(rows - 1):
        for col in range(cols - 1):
            start = row * cols + col
            faces.extend([(start, start + 1, start + cols + 1), (start, start + cols + 1, start + cols)])
    return UsdaMesh('hill', '/hill', grid.reshape(-1, 3), np.array(faces, np.int32).reshape(-1, 3))


def _grid(rows=4, cols=5, surface='relief', dtype=np.float32):
    row, col = np.indices((rows, cols))
    heights = {
        'flat': np.full_like(row, -7),
        'slope': 2 * col - 3 * row + 1,
        'relief': (col * col - 3 * row + col * row) / 8 - 2.25,
    }[surface]
    return np.stack((col * 1.5 - 4, row * 0.25 + 2, heights), axis=-1).astype(dtype)


def _check(actual, expected):
    assert actual.dtype == expected.dtype
    if actual.dtype == np.float64:
        np.testing.assert_array_equal(actual, expected)
        return
    reference = expected.astype(np.float64)
    ratio = np.abs(actual.astype(np.float64) - reference) / ((np.abs(reference) + 1) * 16 * np.finfo(np.float32).eps)
    assert ratio.max() <= 1


@pytest.mark.parametrize('axis', ['Z', 'Y'])
@pytest.mark.parametrize('surface,rows,cols', [('flat', 2, 2), ('slope', 6, 3), ('relief', 4, 7), ('relief', 3, 3)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reconstruct_every_cell(axis, surface, rows, cols, dtype):
    target = _grid(rows, cols, surface, dtype)
    source = target.copy()
    if axis == 'Y':
        source[..., 1] = target[..., 2]
        source[..., 2] = -target[..., 1]
    mesh = _mesh(source)
    rng = np.random.default_rng(906)
    permutation = rng.permutation(rows * cols)
    inverse = np.argsort(permutation)
    faces = rng.permutation(inverse[mesh.triangles])
    faces[::2] = faces[::2, ::-1]
    mesh = replace(mesh, points=mesh.points[permutation], triangles=faces)
    result = import_regular_terrain(mesh, up_axis=axis, base_depth=0.375)
    assert result.mesh is mesh and result.diagnostic is None
    terrain = result.terrain
    assert isinstance(terrain.hfield, HField)
    data = terrain.hfield.hfield_data
    size = terrain.hfield.hfield_size
    indices = terrain.vertex_indices
    assert data.shape == (rows, cols)
    for array in (data, size, terrain.spacing, terrain.geom_pos, indices):
        assert not array.flags.writeable
    np.testing.assert_array_equal(indices, inverse.reshape(rows, cols))
    np.testing.assert_array_equal(mesh.points[indices], source)
    heights = target[..., 2]
    scale = np.ptp(heights) or 1
    _check(terrain.spacing, np.array([1.5, 0.25], dtype))
    _check(size, np.array([0.75 * (cols - 1), 0.125 * (rows - 1), scale, 0.375], dtype))
    _check(terrain.geom_pos, np.array([-4 + 0.75 * (cols - 1), 2 + 0.125 * (rows - 1), heights.min()], dtype))
    _check(data, ((heights.astype(np.float64) - heights.min()) / scale).astype(dtype))
    restored = np.empty_like(target)
    restored[..., 0] = np.linspace(-size[0], size[0], cols, dtype=dtype)
    restored[..., 1] = np.linspace(-size[1], size[1], rows, dtype=dtype)[:, None]
    restored[..., 2] = data * size[2]
    _check(restored + terrain.geom_pos, target)

    rebuilt = Counter()
    for row in range(rows - 1):
        for col in range(cols - 1):
            bottom, top = indices[row:row + 2, col:col + 2]
            rebuilt[tuple(sorted((top[0], bottom[0], top[1])))] += 1
            rebuilt[tuple(sorted((bottom[0], bottom[1], top[1])))] += 1
    assert rebuilt == Counter(tuple(sorted(face)) for face in mesh.triangles)


def test_decimal_spacing():
    grid = _grid()
    grid[..., 0] = [0.1, 0.2, 0.3, 0.4, 0.5]
    grid[..., 1] = np.array([-0.7, -0.4, -0.1, 0.2])[:, None]
    terrain = import_regular_terrain(_mesh(grid)).terrain
    _check(terrain.spacing, np.array([0.1, 0.3], np.float32))
    _check(terrain.geom_pos[:2], np.array([0.3, -0.25], np.float32))


def test_parsed_y_up_mesh():
    mesh, = parse_usda_meshes('''#usda 1.0
    def Mesh "Slope" {
        point3f[] points = [(2,8,-1), (4,10,-1), (4,9,2), (2,6,2)]
        int[] faceVertexCounts = [3,3]
        int[] faceVertexIndices = [0,3,1, 3,2,1]
    }''')
    result = import_regular_terrain(mesh, up_axis='Y')
    assert result.diagnostic is None
    terrain = result.terrain
    np.testing.assert_array_equal(terrain.geom_pos, [3, -0.5, 6])
    np.testing.assert_array_equal(terrain.hfield.hfield_size, [1, 1.5, 4, 1])
    np.testing.assert_array_equal(terrain.hfield.hfield_data, [[0, 0.75], [0.5, 1]])
    np.testing.assert_array_equal(terrain.vertex_indices, [[3, 2], [0, 1]])


def _reject(mesh, reason, **options):
    points, triangles = mesh.points.copy(), mesh.triangles.copy()
    result = import_regular_terrain(mesh, **options)
    assert result.terrain is None
    assert result.mesh is mesh
    assert mesh.path in result.diagnostic and reason in result.diagnostic
    np.testing.assert_array_equal(mesh.points, points)
    np.testing.assert_array_equal(mesh.triangles, triangles)


@pytest.mark.parametrize('start', [0, 10, 22])
def test_missing_cell(start):
    mesh = _mesh(_grid())
    _reject(replace(mesh, triangles=np.delete(mesh.triangles, [start, start + 1], axis=0)), 'missing')


@pytest.mark.parametrize('surface', ['flat', 'relief'])
def test_other_diagonal(surface):
    mesh = _mesh(_grid(surface=surface))
    mesh.triangles[10:12] = [[6, 7, 11], [7, 12, 11]]
    _reject(mesh, 'diagonal')


@pytest.mark.parametrize('face,reason', [
    ([0, 0, 6], 'degenerate'), ([0, 2, 6], 'nonlocal'), ([4, 5, 10], 'nonlocal'),
    ([-1, 1, 6], 'out of range'), ([0, 1, 20], 'out of range'), ([5, 6, 0], 'duplicate'),
])
def test_incompatible_triangle(face, reason):
    mesh = _mesh(_grid())
    mesh.triangles[0] = face
    _reject(mesh, reason)


def test_duplicate_cell_replaces_interior_cell():
    mesh = _mesh(_grid())
    mesh.triangles[10:12] = mesh.triangles[:2, ::-1]
    _reject(mesh, 'duplicate')


@pytest.mark.parametrize('delta', [0, 7])
def test_duplicate_grid_location(delta):
    mesh = _mesh(_grid())
    mesh.points[7] = mesh.points[6] + [0, 0, delta]
    _reject(mesh, 'duplicate grid point')


def test_interior_hole():
    mesh = _mesh(_grid())
    faces = mesh.triangles[~(mesh.triangles == 7).any(axis=1)]
    faces[faces > 7] -= 1
    _reject(replace(mesh, points=np.delete(mesh.points, 7, axis=0), triangles=faces), 'missing grid point')


@pytest.mark.parametrize('axis', [0, 1])
def test_irregular_spacing(axis):
    grid = _grid()
    grid[..., axis][grid[..., axis] == grid[1, 1, axis]] += 0.0625
    _reject(_mesh(grid), 'irregular')


@pytest.mark.parametrize('rows,cols', [(0, 0), (1, 6), (4, 1)])
def test_not_a_surface(rows, cols):
    _reject(_mesh(_grid(rows, cols)), 'two grid lines')


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_nonfinite(value):
    mesh = _mesh(_grid())
    mesh.points[3, 2] = value
    _reject(mesh, 'nonfinite')


def test_unrepresentable_height_detail():
    mesh = _mesh(_grid())
    mesh.points[0, 2] = -1e10
    _reject(mesh, 'height precision')


@pytest.mark.parametrize('depth', [0, -1, np.inf])
def test_bad_depth(depth):
    _reject(_mesh(_grid()), 'base depth', base_depth=depth)


def test_unknown_up_axis():
    _reject(_mesh(_grid()), 'up_axis', up_axis='X')


def test_face_count_and_type():
    mesh = _mesh(_grid())
    _reject(replace(mesh, triangles=mesh.triangles[:-1]), 'missing')
    _reject(replace(mesh, triangles=np.vstack((mesh.triangles, mesh.triangles[0]))), 'extra')
    _reject(replace(mesh, triangles=mesh.triangles.astype(np.float32)), 'integer')
