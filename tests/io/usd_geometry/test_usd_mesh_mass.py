"""Closed-form solid moments and invalid USD triangle surfaces."""

import numpy as np
import pytest

from neuron_sim.io.usd_geometry.usd_mesh_mass import mesh_mass_properties
from neuron_sim.io.usd_geometry.usda_mesh import parse_usda_meshes

TETRA = np.array([[0, 0, 0], [3, 0, 0], [0, 6, 0], [0, 0, 9]])
FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)
BOX = np.array([
    [-3, -6, -9], [3, -6, -9], [3, 6, -9], [-3, 6, -9],
    [-3, -6, 9], [3, -6, 9], [3, 6, 9], [-3, 6, 9],
])
BOX_FACES = np.array([
    [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
    [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
    [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
])
ROTATION = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3


def _check(result, volume, center, covariance, density, dtype):
    mass = density * volume
    expected = {
        'volume': volume,
        'first_moment': volume * center,
        'second_moment': volume * (covariance + np.outer(center, center)),
        'mass': mass,
        'center_of_mass': center,
        'inertia': mass * (np.trace(covariance) * np.eye(3) - covariance),
    }
    ratios = []
    for name, reference in expected.items():
        actual = np.asarray(getattr(result, name))
        assert actual.shape == np.shape(reference) and actual.dtype == dtype
        error = abs(actual.astype(np.float64) - reference)
        ratio = np.max(error / (16 * np.finfo(dtype).eps * (np.abs(reference) + 1)))
        assert ratio <= 1, (name, actual, reference, ratio)
        ratios.append(ratio)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('rotation,shift', [
    (np.eye(3), [0, 0, 0]), (np.eye(3), [2**18, -2**19, 2**20]),
    (ROTATION, [0, 0, 0]), (ROTATION, [-7, 11, 5]),
])
@pytest.mark.parametrize('shape', ['tetrahedron', 'box'])
def test_solid_moments(shape, rotation, shift, reverse, dtype):
    if shape == 'tetrahedron':
        vertices, triangles = TETRA, FACES
        lengths = np.array([3, 6, 9])
        volume = 27.0
        center = lengths / 4
        covariance = (4 * np.diag(lengths**2) - np.outer(lengths, lengths)) / 80
    else:
        vertices, triangles = BOX, BOX_FACES
        volume = 6 * 12 * 18
        center = np.zeros(3)
        covariance = np.diag([6**2, 12**2, 18**2]) / 12
    points = (vertices @ rotation.T + shift).astype(dtype)
    indices = triangles[:, ::-1] if reverse else triangles
    before = points.copy(), indices.copy()
    result = mesh_mass_properties(points, indices, density=2.5)
    _check(result, volume, rotation @ center + shift, rotation @ covariance @ rotation.T, 2.5, dtype)
    np.testing.assert_array_equal(points, before[0])
    np.testing.assert_array_equal(indices, before[1])


def test_usda_unit_simplex():
    mesh, = parse_usda_meshes('''#usda 1.0
    def Mesh "Simplex" {
        point3f[] points = [(0,0,0),(1,0,0),(0,1,0),(0,0,1)]
        int[] faceVertexCounts = [3,3,3,3]
        int[] faceVertexIndices = [0,2,1,0,1,3,0,3,2,1,2,3]
    }''')
    result = mesh_mass_properties(mesh.points, mesh.triangles)
    _check(result, 1 / 6, np.full(3, 0.25), (4 * np.eye(3) - 1) / 80, 1, np.float32)


def test_concave_box_with_inverted_pyramid():
    points = np.vstack([BOX, [0, 0, -3]])
    sides = [[4, 5, 8], [5, 6, 8], [6, 7, 8], [7, 4, 8]]
    triangles = np.vstack([BOX_FACES[:2], sides, BOX_FACES[4:]])
    result = mesh_mass_properties(points, triangles)
    assert result.volume == 1296 - 72 * 12 / 3
    np.testing.assert_array_equal(result.first_moment, [0, 0, -288 * 6])


@pytest.mark.parametrize('scale', [2.0**-10, 2.0**10])
def test_scale_and_unused_point(scale):
    result = mesh_mass_properties(np.vstack([BOX * scale, [1e18] * 3]), BOX_FACES)
    _check(result, 1296 * scale**3, np.zeros(3), np.diag([3, 12, 27]) * scale**2, 1, np.float64)


def test_local_flip():
    triangles = FACES.copy()
    triangles[0] = triangles[0, ::-1]
    with pytest.raises(ValueError, match='winding.*edge'):
        mesh_mass_properties(TETRA, triangles)


def test_missing_face():
    with pytest.raises(ValueError, match='open edge'):
        mesh_mass_properties(TETRA, FACES[1:])


def test_nonmanifold_edge():
    with pytest.raises(ValueError, match='non-manifold edge'):
        mesh_mass_properties(TETRA, np.vstack([FACES, FACES[0]]))


def test_pinched_vertex():
    points = np.vstack([TETRA, -TETRA[1:]])
    triangles = np.vstack([FACES, np.where(FACES, FACES + 3, 0)[:, ::-1]])
    with pytest.raises(ValueError, match='non-manifold vertex 0'):
        mesh_mass_properties(points, triangles)


def test_opposite_disconnected_shells():
    with pytest.raises(ValueError, match='disconnected shells'):
        mesh_mass_properties(np.vstack([TETRA, TETRA + 20]), np.vstack([FACES, FACES[:, ::-1] + 4]))


@pytest.mark.parametrize('height', [0, 1e-18])
def test_collapsed_volume(height):
    points = TETRA.astype(float)
    points[3] = [1, 1, height]
    with pytest.raises(ValueError, match='degenerate volume'):
        mesh_mass_properties(points, FACES)


@pytest.mark.parametrize('points,triangles,reason', [
    (TETRA[:, :2], FACES, 'points'), (TETRA * np.nan, FACES, 'finite'),
    (TETRA, FACES[:0], 'triangles'), (TETRA, FACES[:, :2], 'triangles'),
    (TETRA, FACES.astype(float), 'integer'), (TETRA, FACES - 1, 'index out of range'),
    (TETRA, FACES + 1, 'index out of range'), (TETRA, [[1, 2, 1]], 'repeated index'),
    (np.vstack([TETRA[:3], [1, 0, 0]]), FACES, 'zero area'),
])
def test_bad_geometry(points, triangles, reason):
    with pytest.raises(ValueError, match=reason):
        mesh_mass_properties(points, triangles)


@pytest.mark.parametrize('density', [0, -1, np.inf, np.nan, [1]])
def test_bad_density(density):
    with pytest.raises(ValueError, match='density'):
        mesh_mass_properties(TETRA, FACES, density)


def test_inertia_overflow():
    with pytest.raises(ValueError, match='numeric range'):
        mesh_mass_properties(TETRA.astype(np.float32) * 1e8, FACES)
