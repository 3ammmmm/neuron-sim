"""Samplers: particles (sampled and given), voxel tetrahedra, tetrahedral meshes from arrays, surfaces, cable paths
and placement."""

import math
import sys

import numpy as np
import pytest

from neuron_sim.deformables import samplers, shapes
from neuron_sim.errors import DependencyError, SceneError


def _six_volumes(mesh):
    """Six times the signed volume of every tetrahedron."""
    corners = mesh.points[mesh.tets]
    edge = corners[:, 1:] - corners[:, :1]
    return np.einsum('ij,ij->i', edge[:, 0], np.cross(edge[:, 1], edge[:, 2]))


def _face_uses(tets):
    """How many tetrahedra use each distinct triangle."""
    faces = np.concatenate([tets[:, [1, 2, 3]], tets[:, [0, 2, 3]], tets[:, [0, 1, 3]], tets[:, [0, 1, 2]]])
    return np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)[1]


def _normals(points, faces):
    corners = points[faces]
    return np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), corners.mean(1)


# ---------------------------------------------------------------- particles


def test_grid_particles_fill_a_box_exactly():
    box = shapes.Box((0.2, 0.4, 0.6))
    particles = samplers.sample_particles(box, 0.1)
    assert len(particles.points) == 2 * 4 * 6
    assert particles.points.dtype == np.float64 and particles.volume.dtype == np.float64
    assert np.all(box.contains(particles.points))
    np.testing.assert_allclose(particles.volume, 1e-3)
    assert particles.volume.sum() == pytest.approx(box.volume())
    assert particles.spacing == 0.1
    assert particles.edges is None and particles.faces is None and particles.tets is None


def test_grid_particles_of_a_sphere_match_its_volume():
    sphere = shapes.Sphere(0.5)
    particles = samplers.sample_particles(sphere, 0.05)
    assert np.all(sphere.contains(particles.points))
    assert particles.volume.sum() == pytest.approx(sphere.volume(), rel=0.05)


def test_grid_particles_are_on_a_regular_lattice():
    points = samplers.sample_particles(shapes.Box(0.3), 0.1).points
    np.testing.assert_allclose(np.unique(np.round(points[:, 0], 12)), [-0.1, 0.0, 0.1], atol=1e-12)


def test_poisson_particles_keep_the_minimum_distance():
    box = shapes.Box((0.6, 0.5, 0.4))
    particles = samplers.sample_particles(box, 0.1, sampler='poisson', seed=3)
    points = particles.points
    assert len(points) > 50
    gaps = np.linalg.norm(points[:, None] - points[None], axis=-1)
    np.fill_diagonal(gaps, np.inf)
    assert gaps.min() >= 0.1 * (1 - 1e-12)
    assert np.all(box.contains(points))
    assert particles.volume.sum() == pytest.approx(box.volume())


def test_poisson_particles_are_deterministic_for_a_seed():
    sphere = shapes.Sphere(0.3)
    first = samplers.sample_particles(sphere, 0.08, sampler='poisson', seed=7)
    second = samplers.sample_particles(sphere, 0.08, sampler='poisson', seed=7)
    other = samplers.sample_particles(sphere, 0.08, sampler='poisson', seed=8)
    np.testing.assert_array_equal(first.points, second.points)
    np.testing.assert_array_equal(first.volume, second.volume)
    assert first.points.shape != other.points.shape or not np.array_equal(first.points, other.points)


def test_particles_refuse_bad_arguments():
    with pytest.raises(SceneError, match='sampler'):
        samplers.sample_particles(shapes.Box(1.0), 0.1, sampler='random')
    with pytest.raises(SceneError, match='spacing'):
        samplers.sample_particles(shapes.Box(1.0), -0.1)
    with pytest.raises(SceneError, match='solid'):
        samplers.sample_particles(shapes.Sheet((1.0, 1.0)), 0.1)


@pytest.mark.parametrize('sampler', ['poisson', 'grid'])
@pytest.mark.parametrize('seed', [-1, 1.5, True, '3'])
def test_particles_refuse_a_bad_seed(sampler, seed):
    with pytest.raises(SceneError, match='seed must be a nonnegative integer'):
        samplers.sample_particles(shapes.Box(1.0), 0.25, sampler=sampler, seed=seed)


def test_particles_take_a_numpy_integer_seed():
    first = samplers.sample_particles(shapes.Box(1.0), 0.25, sampler='poisson', seed=np.int64(3))
    second = samplers.sample_particles(shapes.Box(1.0), 0.25, sampler='poisson', seed=3)
    np.testing.assert_array_equal(first.points, second.points)


def _lattice(counts, spacing):
    """Points of a regular lattice with ``counts`` points per axis, ``spacing`` metres apart."""
    axes = [np.arange(count) * spacing for count in counts]
    return np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)


def _median_nearest(points):
    """The median nearest-neighbour distance by comparing every pair."""
    gaps = np.linalg.norm(points[:, None] - points[None], axis=-1)
    np.fill_diagonal(gaps, np.inf)
    return float(np.median(gaps.min(1)))


def test_point_particles_keep_the_points_and_a_given_spacing():
    points = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.3, 0.0]]
    particles = samplers.point_particles(points, 0.05)
    assert isinstance(particles, samplers.Particles)
    assert particles.points.dtype == np.float64
    np.testing.assert_array_equal(particles.points, points)
    np.testing.assert_allclose(particles.volume, 0.05 ** 3)
    assert particles.spacing == 0.05
    single = samplers.point_particles(np.zeros((1, 3), dtype=np.float32), 0.02)
    assert single.points.shape == (1, 3) and single.spacing == 0.02


def test_point_particles_measure_the_spacing_of_a_lattice():
    particles = samplers.point_particles(_lattice((5, 4, 3), 0.02))
    assert particles.spacing == pytest.approx(0.02)
    np.testing.assert_allclose(particles.volume, 0.02 ** 3)


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_point_particles_spacing_is_the_median_nearest_distance(seed):
    rng = np.random.default_rng(seed)
    points = _lattice((8, 8, 8), 0.01) + rng.uniform(-0.003, 0.003, (512, 3))
    assert samplers.point_particles(points).spacing == pytest.approx(_median_nearest(points), rel=1e-12)


def test_point_particles_spacing_of_points_on_a_line_and_a_plane():
    line = np.zeros((50, 3))
    line[:, 1] = np.arange(50) * 0.01
    assert samplers.point_particles(line).spacing == pytest.approx(0.01)
    plane = _lattice((7, 1, 9), 0.03)
    assert samplers.point_particles(plane).spacing == pytest.approx(0.03)


def test_point_particles_spacing_with_a_cluster_and_far_points():
    points = np.concatenate([_lattice((6, 6, 6), 0.01), [[50.0, 0.0, 0.0], [0.0, -80.0, 30.0]]])
    assert samplers.point_particles(points).spacing == pytest.approx(_median_nearest(points), rel=1e-12)
    assert samplers.point_particles(points).spacing == pytest.approx(0.01)


@pytest.mark.parametrize('points, spacing, match', [
    (np.zeros((0, 3)), None, 'no row'),
    (np.zeros((4, 2)), None, r'shape \(n, 3\)'),
    ([[0.0, 0.0, np.nan], [1.0, 0.0, 0.0]], None, 'finite'),
    ('points', None, 'array of numbers'),
    (np.zeros((1, 3)), None, 'single point'),
    (np.zeros((3, 3)), None, 'one place'),
    ([[0.0, 0.0, 0.0]] * 3 + [[1.0, 0.0, 0.0]], None, 'median nearest distance is zero'),
    (np.zeros((2, 3)), 0.0, 'spacing'),
    (np.zeros((2, 3)), float('inf'), 'spacing'),
])
def test_point_particles_refuse_bad_arguments(points, spacing, match):
    with pytest.raises(SceneError, match=match):
        samplers.point_particles(points, spacing)


def test_point_particles_are_placed_like_sampled_particles():
    particles = samplers.point_particles(_lattice((2, 2, 2), 0.1))
    placement = shapes.Placement(pos=(0.0, 0.0, 1.0), scale=2.0)
    placed = samplers.place(particles, placement)
    np.testing.assert_allclose(placed.points, placement.apply(particles.points))
    np.testing.assert_allclose(placed.volume, 0.2 ** 3)
    assert placed.spacing == pytest.approx(0.2)


def _two_small_tets():
    """A closed mesh of two small tetrahedra at opposite corners of its bounds; the centre is outside."""
    corner = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return shapes.Mesh(np.concatenate([corner, corner + 1.0]), np.concatenate([faces, faces + 4]))


def test_particles_refuse_a_spacing_that_leaves_the_shape_empty():
    with pytest.raises(SceneError, match='smaller spacing'):
        samplers.sample_particles(_two_small_tets(), 5.0)
    with pytest.raises(SceneError, match='smaller spacing'):
        samplers.tetrahedralize(_two_small_tets(), 5.0)


# ---------------------------------------------------------------- tetrahedra


@pytest.mark.parametrize('shape', [shapes.Box((0.3, 0.2, 0.1)), shapes.Sphere(0.2), shapes.Cylinder(0.1, 0.25)],
                         ids=lambda shape: type(shape).__name__)
def test_voxel_tets_are_positive_and_fill_the_kept_cubes(shape):
    pitch = 0.05
    mesh = samplers.tetrahedralize(shape, pitch)
    assert mesh.points.dtype == np.float64
    assert mesh.tets.dtype == mesh.faces.dtype == mesh.edges.dtype == np.int64
    six = _six_volumes(mesh)
    assert np.all(six > 0)
    np.testing.assert_allclose(six, pitch ** 3, rtol=1e-9)
    assert len(mesh.tets) % 6 == 0
    voxels = len(mesh.tets) // 6
    assert six.sum() / 6 == pytest.approx(voxels * pitch ** 3)
    assert len(np.unique(mesh.tets)) == len(mesh.points)              # no unused node


def test_voxel_tets_of_a_box_cover_it_exactly():
    box = shapes.Box((0.3, 0.2, 0.1))
    mesh = samplers.tetrahedralize(box, 0.05)
    assert len(mesh.tets) == 6 * 6 * 4 * 2
    assert len(mesh.points) == 7 * 5 * 3
    assert _six_volumes(mesh).sum() / 6 == pytest.approx(box.volume())


def test_voxel_tets_are_conforming():
    mesh = samplers.tetrahedralize(shapes.Sphere(0.2), 0.05)
    uses = _face_uses(mesh.tets)
    assert set(uses.tolist()) <= {1, 2}
    assert np.count_nonzero(uses == 1) == len(mesh.faces)


def test_voxel_boundary_faces_point_outward():
    box = shapes.Box((0.3, 0.2, 0.1))
    mesh = samplers.tetrahedralize(box, 0.05)
    normals, centres = _normals(mesh.points, mesh.faces)
    assert np.all(np.einsum('ij,ij->i', normals, centres) > 0)
    area = np.linalg.norm(normals, axis=1).sum() / 2
    assert area == pytest.approx(2 * (0.3 * 0.2 + 0.3 * 0.1 + 0.2 * 0.1))


def test_voxel_edges_are_unique_and_sorted():
    mesh = samplers.tetrahedralize(shapes.Box(0.1), 0.05)
    edges = mesh.edges
    assert np.all(edges[:, 0] < edges[:, 1])
    assert len(np.unique(edges, axis=0)) == len(edges)
    np.testing.assert_array_equal(edges, np.unique(edges, axis=0))


def test_voxel_tets_are_deterministic():
    first = samplers.tetrahedralize(shapes.Ellipsoid((0.2, 0.1, 0.15)), 0.04)
    second = samplers.tetrahedralize(shapes.Ellipsoid((0.2, 0.1, 0.15)), 0.04)
    for name in ('points', 'tets', 'faces', 'edges'):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))


def test_voxel_tets_of_a_closed_mesh():
    mesh = shapes.Mesh(*shapes.Box((0.2, 0.2, 0.2)).surface(0.1))
    tets = samplers.tetrahedralize(mesh, 0.05)
    assert _six_volumes(tets).sum() / 6 == pytest.approx(0.008)


def test_tetrahedralize_refuses_unknown_methods_and_missing_packages(monkeypatch):
    with pytest.raises(SceneError, match='method'):
        samplers.tetrahedralize(shapes.Box(1.0), 0.5, method='delaunay')
    monkeypatch.setitem(sys.modules, 'tetgen', None)
    monkeypatch.setitem(sys.modules, 'pytetwild', None)
    with pytest.raises(DependencyError, match='pip install tetgen'):
        samplers.tetrahedralize(shapes.Box(1.0), 0.5, method='tetgen')
    with pytest.raises(DependencyError, match='pip install pytetwild'):
        samplers.tetrahedralize(shapes.Box(1.0), 0.5, method='tetwild')


def test_tet_mesh_orients_compacts_and_finds_the_boundary():
    nodes = [[9.0, 9.0, 9.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    mesh = samplers.tet_mesh(nodes, [[1, 3, 2, 4]])                     # negative as given
    np.testing.assert_array_equal(mesh.points, nodes[1:])
    np.testing.assert_array_equal(mesh.tets, [[0, 2, 3, 1]])            # renumbered, last two swapped
    assert _six_volumes(mesh)[0] == pytest.approx(1.0)
    assert len(mesh.faces) == 4 and len(mesh.edges) == 6
    normals, centres = _normals(mesh.points, mesh.faces)
    inside = mesh.points.mean(0)
    assert np.all(np.einsum('ij,ij->i', normals, centres - inside) > 0)


def test_tet_mesh_keeps_the_numbering_or_refuses_unused_nodes():
    nodes = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [9.0, 9.0, 9.0]]
    with pytest.raises(SceneError, match=r'1 of the 5 nodes belong to no tetrahedron \(nodes 4\)'):
        samplers.tet_mesh(nodes, [[0, 1, 2, 3]], keep_numbering=True)
    kept = samplers.tet_mesh(nodes[:4], [[0, 1, 3, 2]], keep_numbering=True)    # negative as given
    np.testing.assert_array_equal(kept.points, nodes[:4])
    np.testing.assert_array_equal(kept.tets, [[0, 1, 2, 3]])
    np.testing.assert_array_equal(samplers.tet_mesh(nodes, [[0, 1, 2, 3]]).points, nodes[:4])   # default drops


def test_tet_mesh_of_two_tets_shares_one_face():
    nodes = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]
    mesh = samplers.tet_mesh(nodes, [[0, 1, 2, 3], [1, 2, 3, 4]])
    assert len(mesh.faces) == 6
    assert len(mesh.edges) == 9


@pytest.mark.parametrize('tets', [[[0, 1, 2, 2]], [[0, 1, 2, 5]], [[0, 1, 2]], np.zeros((0, 4), int)])
def test_tet_mesh_refuses_bad_tets(tets):
    nodes = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    with pytest.raises(SceneError):
        samplers.tet_mesh(nodes, tets)


def test_tet_mesh_refuses_a_flat_tet():
    nodes = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
    with pytest.raises(SceneError, match='degenerate'):
        samplers.tet_mesh(nodes, [[0, 1, 2, 3]])


# ---------------------------------------------------------------- surfaces


def test_surface_of_a_sphere_is_a_closed_manifold():
    surface = samplers.surface_mesh(shapes.Sphere(0.5), 0.1)
    edges = np.sort(np.concatenate([surface.faces[:, [0, 1]], surface.faces[:, [1, 2]], surface.faces[:, [2, 0]]]), 1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 2)
    assert len(surface.points) - len(surface.edges) + len(surface.faces) == 2      # Euler: a sphere
    assert surface.tets is None


def test_surface_of_a_sheet_is_an_open_grid():
    surface = samplers.surface_mesh(shapes.Sheet((1.0, 0.5)), 0.25)
    assert len(surface.points) == 5 * 3 and len(surface.faces) == 2 * 4 * 2
    assert len(surface.points) - len(surface.edges) + len(surface.faces) == 1      # Euler: a disc
    assert surface.points.dtype == np.float64 and surface.faces.dtype == np.int64


def test_surface_mesh_welds_and_cleans_arrays():
    vertices = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0],
                [0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [5.0, 5.0, 5.0]]
    faces = [[0, 1, 2], [3, 4, 5], [0, 1, 2], [0, 3, 1]]       # a repeat and a degenerate triangle
    surface = samplers.surface_mesh((vertices, faces))
    assert len(surface.points) == 4
    np.testing.assert_array_equal(surface.faces, [[0, 1, 2], [0, 2, 3]])
    np.testing.assert_array_equal(surface.edges, [[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]])


def test_surface_mesh_refuses_a_non_manifold_edge():
    vertices = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
    faces = [[0, 1, 2], [0, 1, 3], [0, 1, 4]]
    with pytest.raises(SceneError, match='non-manifold edge'):
        samplers.surface_mesh((vertices, faces))


def test_surface_points_cover_the_box_and_face_outward():
    box = shapes.Box((0.3, 0.2, 0.1))
    points, normals, areas = samplers.surface_points(box, 0.05)
    assert areas.sum() == pytest.approx(2 * (0.3 * 0.2 + 0.3 * 0.1 + 0.2 * 0.1))
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
    assert np.all(np.einsum('ij,ij->i', normals, points) > 0)
    assert np.all(np.abs(points) <= np.array([0.15, 0.1, 0.05]) + 1e-12)


def test_surface_points_split_large_triangles():
    big = shapes.Mesh(*shapes.Box(1.0).surface(1.0))                   # 12 triangles with 1 m legs
    points, _, areas = samplers.surface_points(big, 0.25)
    assert len(points) == 12 * 4 ** 2
    assert areas.sum() == pytest.approx(6.0)


# ---------------------------------------------------------------- cables


def test_cable_path_keeps_the_end_points():
    line = shapes.Polyline([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    path = samplers.cable_path(line, 0.3)
    assert len(path.points) == 8
    np.testing.assert_array_equal(path.points[0], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(path.points[-1], [1.0, 1.0, 0.0])
    np.testing.assert_array_equal(path.edges, np.stack([np.arange(7), np.arange(1, 8)], 1))
    assert np.all(np.linalg.norm(np.diff(path.points, axis=0), axis=1) <= 2 / 7 + 1e-12)
    assert path.faces is None and path.tets is None


def test_cable_path_takes_an_array():
    path = samplers.cable_path([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], 0.25)
    np.testing.assert_allclose(path.points[:, 2], [0.0, 0.25, 0.5, 0.75, 1.0])


# ---------------------------------------------------------------- placement


def test_place_with_a_reflection_keeps_tets_positive_and_faces_outward():
    mesh = samplers.tetrahedralize(shapes.Box((0.3, 0.2, 0.1)), 0.05)
    centre = np.array([1.0, 2.0, 3.0])
    placed = samplers.place(mesh, shapes.Placement(pos=centre, scale=(-1.0, 1.0, 1.0)))
    assert isinstance(placed, samplers.TetMesh)
    assert np.all(_six_volumes(placed) > 0)
    normals, centres = _normals(placed.points, placed.faces)
    assert np.all(np.einsum('ij,ij->i', normals, centres - centre) > 0)
    np.testing.assert_array_equal(placed.edges, mesh.edges)


def test_place_rotates_and_scales_particles():
    particles = samplers.sample_particles(shapes.Box(0.2), 0.1)
    half = math.sqrt(0.5)
    placement = shapes.Placement(pos=(0.0, 0.0, 1.0), quat=(half, 0.0, 0.0, half), scale=(2.0, 1.0, -1.0))
    placed = samplers.place(particles, placement)
    np.testing.assert_allclose(placed.points, placement.apply(particles.points))
    np.testing.assert_allclose(placed.volume, particles.volume * 2.0)
    assert placed.spacing == pytest.approx(0.2)


def test_place_keeps_a_mirrored_closed_surface_facing_outward():
    surface = samplers.surface_mesh(shapes.Sphere(0.2), 0.05)
    placed = samplers.place(surface, shapes.Placement(scale=(1.0, 1.0, -2.0)))
    normals, centres = _normals(placed.points, placed.faces)
    assert np.all(np.einsum('ij,ij->i', normals, centres) > 0)


def test_records_are_read_only():
    mesh = samplers.tetrahedralize(shapes.Box(0.1), 0.05)
    with pytest.raises(ValueError):
        mesh.points[0, 0] = 1.0
