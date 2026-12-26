"""Shapes of deformable bodies: placement maths, bounds, inside tests and closed surface triangulations."""

import math
import sys

import numpy as np
import pytest

from neuron_sim.deformables import shapes
from neuron_sim.errors import SceneError


def _edge_counts(faces):
    """How many faces use each undirected edge."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    return np.unique(edges, axis=0, return_counts=True)[1]


def _signed_volume(vertices, faces):
    corners = vertices[faces]
    return np.einsum('ij,ij->i', corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6.0


# ---------------------------------------------------------------- placement


def test_placement_rotates_scales_and_shifts():
    half = math.sqrt(0.5)
    placement = shapes.Placement(pos=(1.0, 2.0, 3.0), quat=(half, 0.0, 0.0, half), scale=(2.0, 1.0, 1.0))
    world = placement.apply([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    # x is doubled, then a quarter turn about z sends x to y and y to -x.
    np.testing.assert_allclose(world, [[1.0, 4.0, 3.0], [0.0, 2.0, 3.0]], atol=1e-12)
    assert world.dtype == np.float64


def test_placement_rotate_ignores_scale_and_position():
    half = math.sqrt(0.5)
    placement = shapes.Placement(pos=(5.0, 5.0, 5.0), quat=(half, half, 0.0, 0.0), scale=3.0)
    np.testing.assert_allclose(placement.rotate([0.0, 1.0, 0.0]), [[0.0, 0.0, 1.0]], atol=1e-12)


def test_placement_normalises_the_quaternion_and_broadcasts_a_scalar_scale():
    placement = shapes.Placement(quat=(2.0, 0.0, 0.0, 0.0), scale=0.5)
    assert placement.quat == (1.0, 0.0, 0.0, 0.0)
    assert placement.scale == (0.5, 0.5, 0.5)
    np.testing.assert_allclose(placement.rotation(), np.eye(3))


def test_placement_rotation_is_orthonormal():
    placement = shapes.Placement(quat=(0.3, -0.2, 0.9, 0.1))
    rotation = placement.rotation()
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_placement_mirrors_with_an_odd_number_of_negative_factors():
    assert shapes.Placement(scale=(-1.0, 1.0, 1.0)).mirrors()
    assert not shapes.Placement(scale=(-1.0, -1.0, 1.0)).mirrors()
    assert not shapes.Placement().mirrors()


@pytest.mark.parametrize('arguments', [{'scale': 0.0}, {'quat': (0, 0, 0, 0)}, {'pos': (0.0, math.nan, 0.0)},
                                       {'pos': (1.0, 2.0)}])
def test_placement_refuses_bad_values(arguments):
    with pytest.raises(SceneError):
        shapes.Placement(**arguments)


# ---------------------------------------------------------------- primitives


def test_box_bounds_and_contains():
    box = shapes.Box((0.2, 0.4, 0.6))
    lower, upper = box.bounds()
    np.testing.assert_allclose(lower, [-0.1, -0.2, -0.3])
    np.testing.assert_allclose(upper, [0.1, 0.2, 0.3])
    inside = box.contains([[0.0, 0.0, 0.0], [0.1, 0.2, 0.3], [0.11, 0.0, 0.0], [0.0, 0.0, -0.31]])
    assert inside.tolist() == [True, True, False, False]
    assert box.volume() == pytest.approx(0.048)


def test_box_accepts_a_number_for_a_cube():
    assert shapes.Box(0.5).size == (0.5, 0.5, 0.5)


def test_sphere_bounds_and_contains():
    sphere = shapes.Sphere(0.5)
    lower, upper = sphere.bounds()
    np.testing.assert_allclose(lower, [-0.5] * 3)
    np.testing.assert_allclose(upper, [0.5] * 3)
    assert sphere.contains([[0.5, 0.0, 0.0], [0.28, 0.28, 0.28], [0.29, 0.29, 0.29]]).tolist() == [True, True, False]
    assert sphere.volume() == pytest.approx(4 / 3 * math.pi * 0.125)


def test_ellipsoid_bounds_and_contains():
    ellipsoid = shapes.Ellipsoid((0.1, 0.2, 0.3))
    np.testing.assert_allclose(ellipsoid.bounds()[1], [0.1, 0.2, 0.3])
    points = [[0.0, 0.0, 0.3], [0.0, 0.19, 0.0], [0.09, 0.0, 0.15], [0.0, 0.0, 0.31]]
    assert ellipsoid.contains(points).tolist() == [True, True, False, False]


def test_cylinder_bounds_and_contains():
    cylinder = shapes.Cylinder(radius=0.1, length=0.4)
    np.testing.assert_allclose(cylinder.bounds()[1], [0.1, 0.1, 0.2])
    points = [[0.1, 0.0, 0.2], [0.07, 0.07, 0.0], [0.08, 0.08, 0.0], [0.0, 0.0, 0.21]]
    assert cylinder.contains(points).tolist() == [True, True, False, False]
    assert cylinder.volume() == pytest.approx(math.pi * 0.01 * 0.4)


def test_capsule_bounds_and_contains():
    capsule = shapes.Capsule(radius=0.1, length=0.4)
    np.testing.assert_allclose(capsule.bounds()[1], [0.1, 0.1, 0.3])
    points = [[0.0, 0.0, 0.3], [0.1, 0.0, 0.2], [0.07, 0.0, 0.26], [0.08, 0.0, 0.27], [0.0, 0.0, 0.31]]
    assert capsule.contains(points).tolist() == [True, True, True, False, False]


@pytest.mark.parametrize('make', [lambda: shapes.Box((1.0, -1.0, 1.0)), lambda: shapes.Sphere(0.0),
                                  lambda: shapes.Sphere(math.inf), lambda: shapes.Ellipsoid((1.0, 1.0)),
                                  lambda: shapes.Cylinder(0.1, -0.2), lambda: shapes.Capsule(math.nan, 0.2),
                                  lambda: shapes.Sheet((1.0, 0.0)), lambda: shapes.Sheet((1.0, 1.0), 'w')])
def test_bad_sizes_are_refused(make):
    with pytest.raises(SceneError):
        make()


SOLIDS = [shapes.Box((0.3, 0.2, 0.1)), shapes.Sphere(0.2), shapes.Ellipsoid((0.1, 0.2, 0.15)),
          shapes.Cylinder(0.1, 0.3), shapes.Capsule(0.1, 0.2)]


@pytest.mark.parametrize('shape', SOLIDS, ids=lambda shape: type(shape).__name__)
def test_primitive_surfaces_are_closed_and_face_outward(shape):
    vertices, faces = shape.surface(0.03)
    assert vertices.dtype == np.float64 and faces.dtype == np.int64
    assert np.all(_edge_counts(faces) == 2)
    assert shapes.Mesh(vertices, faces).watertight()
    volume = _signed_volume(vertices, faces)
    assert 0.9 * shape.volume() < volume <= shape.volume() * (1 + 1e-9)
    lower, upper = shape.bounds()
    assert np.all(vertices >= lower - 1e-12) and np.all(vertices <= upper + 1e-12)


@pytest.mark.parametrize('shape', SOLIDS, ids=lambda shape: type(shape).__name__)
def test_primitive_surfaces_are_deterministic(shape):
    first, second = shape.surface(0.05), shape.surface(0.05)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])


def test_box_surface_edges_follow_the_spacing():
    vertices, faces = shapes.Box((0.3, 0.2, 0.1)).surface(0.05)
    corners = vertices[faces]
    lengths = np.linalg.norm(corners - corners[:, [1, 2, 0]], axis=2)
    assert lengths.max() <= 0.05 * math.sqrt(2) + 1e-12
    # 6 x 4 x 2 cells per axis: (7 x 5 x 3) grid points minus the (5 x 3 x 1) interior ones.
    assert len(vertices) == 7 * 5 * 3 - 5 * 3 * 1


# ---------------------------------------------------------------- mesh


def test_mesh_contains_matches_the_box_it_was_made_from():
    box = shapes.Box((0.3, 0.2, 0.1))
    mesh = shapes.Mesh(*box.surface(0.05))
    rng = np.random.default_rng(0)
    points = rng.uniform(-0.2, 0.2, size=(400, 3))
    near = np.any(np.abs(np.abs(points) - np.array([0.15, 0.1, 0.05])) < 1e-3, axis=1)
    points = points[~near]
    np.testing.assert_array_equal(mesh.contains(points), box.contains(points))
    assert mesh.volume() == pytest.approx(box.volume())
    np.testing.assert_allclose(mesh.bounds()[0], box.bounds()[0])


def test_mesh_contains_ignores_the_winding_sense():
    vertices, faces = shapes.Sphere(0.2).surface(0.05)
    inward = shapes.Mesh(vertices, faces[:, [0, 2, 1]])
    assert inward.contains([[0.0, 0.0, 0.0], [0.0, 0.0, 0.25]]).tolist() == [True, False]


def test_mesh_that_is_not_watertight_is_refused():
    vertices, faces = shapes.Box(1.0).surface(0.5)
    open_mesh = shapes.Mesh(vertices, faces[1:])
    assert not open_mesh.watertight()
    with pytest.raises(SceneError, match='watertight'):
        open_mesh.contains([[0.0, 0.0, 0.0]])
    with pytest.raises(SceneError, match='watertight'):
        open_mesh.volume()


def test_mesh_with_inconsistent_winding_is_refused():
    vertices, faces = shapes.Box(1.0).surface(0.5)
    faces = faces.copy()
    faces[0] = faces[0, [0, 2, 1]]
    with pytest.raises(SceneError, match='watertight'):
        shapes.Mesh(vertices, faces).contains([[0.0, 0.0, 0.0]])


def test_mesh_arrays_are_read_only_copies():
    vertices, faces = shapes.Box(1.0).surface(0.5)
    mesh = shapes.Mesh(vertices, faces)
    vertices[0] = 9.0
    assert not np.any(mesh.vertices == 9.0)
    with pytest.raises(ValueError):
        mesh.vertices[0, 0] = 1.0


@pytest.mark.parametrize('faces', [[[0, 1, 5]], [[0, 1]], np.zeros((0, 3), int), [[0.0, 1.0, 2.0]]])
def test_mesh_refuses_bad_faces(faces):
    with pytest.raises(SceneError):
        shapes.Mesh(np.eye(3), faces)


def test_mesh_load_reads_an_obj_file_without_trimesh(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'trimesh', None)
    path = tmp_path / 'tet.obj'
    path.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n')
    mesh = shapes.Mesh.load(path, scale=2.0)
    np.testing.assert_allclose(mesh.vertices[3], [0.0, 0.0, 2.0])
    assert mesh.watertight()
    assert mesh.volume() == pytest.approx(8.0 / 6.0)
    assert mesh.contains([[0.2, 0.2, 0.2], [1.0, 1.0, 1.0]]).tolist() == [True, False]


# ---------------------------------------------------------------- sheet and polyline


@pytest.mark.parametrize('axis', ['x', 'y', 'z'])
def test_sheet_surface_is_a_grid_facing_its_normal_axis(axis):
    sheet = shapes.Sheet((1.0, 0.5), normal_axis=axis)
    vertices, faces = sheet.surface(0.1)
    assert len(vertices) == 11 * 6 and len(faces) == 2 * 10 * 5
    normal = 'xyz'.index(axis)
    np.testing.assert_array_equal(vertices[:, normal], 0.0)
    corners = vertices[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    assert np.all(normals[:, normal] > 0)
    lower, upper = sheet.bounds()
    assert upper[normal] == lower[normal] == 0.0
    assert sorted(np.delete(upper - lower, normal).tolist()) == [0.5, 1.0]


def test_sheet_has_no_inside():
    assert not hasattr(shapes.Sheet((1.0, 1.0)), 'contains')
    assert shapes.Sheet not in shapes.SOLIDS


def test_polyline_length_and_resample_keep_the_end_points():
    line = shapes.Polyline([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 2.0, 0.0]])
    assert line.length() == pytest.approx(3.0)
    points = line.resample(0.25)
    assert len(points) == 13
    np.testing.assert_array_equal(points[0], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(points[-1], [1.0, 2.0, 0.0])
    np.testing.assert_allclose(points[4], [1.0, 0.0, 0.0], atol=1e-12)


@pytest.mark.parametrize('spacing', [1e-7, 1e-320], ids=['tiny', 'denormal'])
@pytest.mark.parametrize('cut', [lambda spacing: shapes.Sheet((1.0, 1.0)).surface(spacing),
                                 lambda spacing: shapes.Polyline.line((0, 0, 0), (0, 0, 3)).resample(spacing),
                                 lambda spacing: shapes.Box((1.0, 1.0, 1.0)).surface(spacing),
                                 lambda spacing: shapes.Sphere(1.0).surface(spacing)],
                         ids=['sheet', 'polyline', 'box', 'sphere'])
def test_a_spacing_that_cuts_too_many_vertices_is_refused(cut, spacing):
    with pytest.raises(SceneError, match='larger spacing'):
        cut(spacing)


def test_polyline_line_is_a_straight_segment():
    line = shapes.Polyline.line((0.0, 0.0, 0.0), (0.0, 0.0, 2.0))
    points = line.resample(0.5)
    np.testing.assert_allclose(points[:, 2], [0.0, 0.5, 1.0, 1.5, 2.0])
    lower, upper = line.bounds()
    np.testing.assert_array_equal(upper, [0.0, 0.0, 2.0])


@pytest.mark.parametrize('points', [[[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]],
                                    [[0.0, 0.0, 0.0], [math.nan, 0.0, 0.0]]])
def test_polyline_refuses_bad_points(points):
    with pytest.raises(SceneError):
        shapes.Polyline(points)
