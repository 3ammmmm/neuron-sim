"""Hand-counted cloth topology and rest-state checks through the NumPy references."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.io.usd.usd_cloth_layout import build_usd_cloth_layout
from neuron_sim.io.usd_geometry.usda_mesh import UsdaMesh, parse_usda_meshes
from neuron_sim.cloth.core.cloth_hinge_bending.reference import cloth_hinge_bending
from neuron_sim.cloth.core.cloth_node_step.reference import cloth_node_step
from neuron_sim.cloth.core.cloth_orthotropic.reference import cloth_orthotropic
from neuron_sim.cloth.core.surface_green_strain import surface_green_strain
from neuron_sim.cloth.core.surface_triangle_deformation.reference import surface_triangle_deformation


def _mesh(points, triangles, dtype=np.float32):
    return UsdaMesh('Sheet', '/Sheet', np.array(points, dtype), np.array(triangles, np.int32))


def _sheet():
    return _mesh([[0, 0, 0], [2, 0, 0], [0, 1, 0], [2, 1, 0]], [[0, 1, 2], [2, 1, 3]])


def test_parsed_single_face():
    mesh, = parse_usda_meshes('''#usda 1.0
    def Mesh "Sail" {
        point3f[] points = [(4,2,1), (2,5,1), (2,2,1), (9,9,9)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [2,0,1]
    }''')
    layout = build_usd_cloth_layout(mesh, [[2, 1], [3, 5], [1, 1], [0, 0]], [3, 0, 3])
    assert_array_equal(layout.points, mesh.points)
    assert_array_equal(layout.triangles, [[2, 0, 1]])
    assert_array_equal(layout.reference, [[[2, 2, 1], [4, 2, 1], [2, 5, 1]]])
    assert_array_equal(layout.material, [[[1, 1], [2, 1], [3, 5]]])
    assert_array_equal(layout.reference_area, [3])
    assert_array_equal(layout.material_area, [2])
    assert_array_equal(layout.material_inverse, [[[1, -0.5], [0, 0.25]]])
    assert_array_equal(layout.boundary_edges, [[2, 0], [0, 1], [1, 2]])
    assert layout.hinges.shape == (0, 4)
    assert layout.rest_angle.shape == (0,)
    assert_array_equal(layout.fixed_nodes, [0, 3])
    assert_array_equal(layout.fixed, [True, False, False, True])
    for table in (layout.triangles, layout.hinges, layout.boundary_edges, layout.fixed_nodes):
        assert table.dtype == np.int32
    assert layout.fixed.dtype == np.bool_


@pytest.mark.parametrize('seam', [False, True])
def test_two_faces(seam):
    mesh = _sheet()
    corners = [[[0, 0], [2, 0], [0, 1]], [[8, 1], [6, 0], [6, 1]]]
    layout = build_usd_cloth_layout(mesh, corners if seam else mesh.points[:, :2], [])
    assert_array_equal(layout.hinges, [[1, 2, 0, 3]])
    assert_array_equal(layout.boundary_edges, [[0, 1], [2, 0], [1, 3], [3, 2]])
    assert_array_equal(layout.triangles, [[0, 1, 2], [2, 1, 3]])
    assert_array_equal(layout.rest_angle, [0])
    assert_array_equal(layout.material_area, [1, 1])
    assert_array_equal(layout.material[1], corners[1] if seam else [[0, 1], [2, 0], [2, 1]])
    if seam:
        assert_array_equal(layout.material_inverse[1], [[0, -1], [-0.5, 1]])
    assert layout.fixed_nodes.shape == (0,)
    assert_array_equal(layout.fixed, [False] * 4)


def test_square_with_hole():
    coords = [[0, 0], [4, 0], [4, 4], [0, 4], [1, 1], [3, 1], [3, 3], [1, 3]]
    mesh = _mesh([[*point, 0] for point in coords], [
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ])
    layout = build_usd_cloth_layout(mesh, coords, [4, 7])
    assert_array_equal(layout.boundary_edges, [
        [0, 1], [5, 4], [1, 2], [6, 5], [2, 3], [7, 6], [3, 0], [4, 7],
    ])
    assert_array_equal(layout.hinges, [
        [1, 5, 0, 6], [5, 0, 1, 4], [4, 0, 5, 3], [2, 6, 1, 7],
        [6, 1, 2, 5], [3, 7, 2, 4], [7, 2, 3, 6], [4, 3, 0, 7],
    ])
    assert_array_equal(layout.reference_area, [2, 1] * 4)
    assert_array_equal(layout.rest_angle, np.zeros(8))


def test_coincident_disconnected_nodes_are_not_welded():
    mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]] * 2, [[0, 1, 2], [3, 4, 5]])
    layout = build_usd_cloth_layout(mesh, mesh.points[:, :2], [0])
    assert layout.hinges.shape == (0, 4)
    assert_array_equal(layout.boundary_edges, [[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3]])
    assert_array_equal(layout.fixed, [True, False, False, False, False, False])


def test_closed_surface():
    mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                 [[0, 1, 2], [1, 0, 3], [2, 1, 3], [0, 2, 3]])
    layout = build_usd_cloth_layout(mesh, [[[0, 0], [1, 0], [0, 1]]] * 4, [True] * 4)
    assert layout.boundary_edges.shape == (0, 2)
    assert_array_equal(layout.hinges, [
        [0, 1, 2, 3], [1, 2, 0, 3], [2, 0, 1, 3], [0, 3, 1, 2], [3, 1, 0, 2], [3, 2, 1, 0],
    ])
    assert_array_equal(layout.fixed_nodes, [0, 1, 2, 3])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('height,nenv', [(1, 1), (-1, 7), (1, 129)])
def test_folded_seam_at_rest(dtype, height, nenv):
    mesh = _mesh([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, height]], [[0, 1, 2], [1, 0, 3]], dtype)
    material = [[[0, 0], [2, 0], [0, 1]], [[8, 2], [8, 0], [9, 0]]]
    layout = build_usd_cloth_layout(mesh, material, [1, 3])
    for table in (layout.points, layout.reference, layout.reference_area, layout.material,
                  layout.material_area, layout.material_inverse, layout.rest_angle):
        assert table.dtype == dtype
    assert_array_equal(layout.hinges, [[0, 1, 2, 3]])
    assert_array_equal(layout.rest_angle, [dtype(-height * np.pi / 2)])
    position = np.broadcast_to(layout.points, (nenv, 4, 3))
    deformation = surface_triangle_deformation(layout.reference, position[:, layout.triangles])
    assert deformation.valid.all()
    assert_array_equal(surface_green_strain(deformation.gradient, deformation.valid), 0)
    membrane = cloth_orthotropic(layout.material, position, layout.triangles, 3, 5, 7)
    bending = cloth_hinge_bending(position, layout.hinges, layout.rest_angle, 11)
    assert membrane.valid.all() and bending.valid.all()
    assert_array_equal(membrane.force, 0)
    assert_array_equal(bending.energy, 0)
    assert_array_equal(bending.force, 0)
    zero = np.zeros_like(position)
    state = cloth_node_step(layout.triangles, membrane.force, layout.hinges, bending.force, zero,
                            [1, 0, 1, 0], position, zero, layout.fixed, layout.points, 0.125)
    assert_array_equal(state.position, position)
    assert_array_equal(state.velocity, 0)
    assert_array_equal(state.reaction, 0)


def test_float32_oblique_fold():
    mesh = _mesh([[0, 0, 0], [3, 0, 0], [1, 2, 0], [2, -3, 2]], [[0, 1, 2], [1, 0, 3]])
    layout = build_usd_cloth_layout(mesh, [[0, 0], [3, 1], [1, 2], [2, -3]], [])
    expected = [
        (layout.reference_area, [3, 1.5 * np.sqrt(13)]),
        (layout.material_area, [2.5, 5.5]),
        (layout.rest_angle, [-np.arctan2(2, 3)]),
        (layout.material_inverse, [np.array([[2, -1], [-1, 3]]) / 5, np.array([[-4, 1], [1, -3]]) / 11]),
    ]
    for actual, reference in expected:
        bound = 16 * np.finfo(np.float32).eps * (np.abs(reference) + 1)
        ratio = np.abs(actual.astype(np.float64) - reference) / bound
        assert np.all(ratio <= 1)


def test_no_faces():
    mesh = _mesh([[1, 2, 3]], np.empty((0, 3)))
    layout = build_usd_cloth_layout(mesh, [[0, 0]], [0])
    assert layout.reference.shape == (0, 3, 3)
    assert layout.material.shape == (0, 3, 2)
    assert layout.material_inverse.shape == (0, 2, 2)
    assert layout.boundary_edges.shape == (0, 2)
    assert layout.hinges.shape == (0, 4)
    assert_array_equal(layout.fixed, [True])


def test_snapshot():
    mesh = _sheet()
    coords = mesh.points[mesh.triangles, :2]
    mask = np.array([False, True, True, False])
    layout = build_usd_cloth_layout(mesh, coords, mask)
    mesh.points.fill(0)
    mesh.triangles.fill(0)
    coords.fill(0)
    mask.fill(False)
    assert_array_equal(layout.points, _sheet().points)
    assert_array_equal(layout.triangles, _sheet().triangles)
    assert_array_equal(layout.material[1], [[0, 1], [2, 0], [2, 1]])
    assert_array_equal(layout.fixed, [False, True, True, False])


@pytest.mark.parametrize('selection', [[-1], [4], [0, 2**32], np.array([2**63], np.uint64)])
def test_bad_fixed_index(selection):
    mesh = _sheet()
    with pytest.raises(IndexError, match='fixed') as caught:
        build_usd_cloth_layout(mesh, mesh.points[:, :2], selection)
    assert isinstance(caught.value, ValueError)


@pytest.mark.parametrize('selection', [[1.5], [True], [[0, 1]], None])
def test_bad_selection(selection):
    mesh = _sheet()
    with pytest.raises(ValueError, match='fixed'):
        build_usd_cloth_layout(mesh, mesh.points[:, :2], selection)


@pytest.mark.parametrize('faces,reason', [
    ([[0, 1, 2], [1, 0, 3], [0, 1, 4]], 'non-manifold'),
    ([[0, 1, 2], [0, 1, 3]], 'winding'),
    ([[0, 1, 2], [2, 1, 0]], 'duplicate'),
])
def test_invalid_adjacency(faces, reason):
    mesh = _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], faces)
    with pytest.raises(ValueError, match=reason):
        build_usd_cloth_layout(mesh, [[[0, 0], [1, 0], [0, 1]]] * len(faces), [])


@pytest.mark.parametrize('index', [-1, 4])
def test_bad_triangle_index(index):
    mesh = _sheet()
    mesh.triangles[1, 2] = index
    with pytest.raises(IndexError, match='triangle') as caught:
        build_usd_cloth_layout(mesh, mesh.points[:, :2], [])
    assert isinstance(caught.value, ValueError)


@pytest.mark.parametrize('point', [[2, 0, 0], [4, -1, 0], [np.inf, 1, 0]])
def test_bad_geometry(point):
    mesh = _sheet()
    coords = mesh.points[:, :2].copy()
    mesh.points[3] = point
    with pytest.raises(ValueError, match='reference|points'):
        build_usd_cloth_layout(mesh, coords, [])


@pytest.mark.parametrize('coords', [
    None, np.zeros((3, 2)), np.zeros((2, 2, 3)), np.zeros((4, 2)),
    [[0, 0], [2, 0], [0, 1], [4, -1]], [[0, 0], [2, 0], [0, 1], [np.nan, 1]],
    [[[0, 0], [1, 0], [0, 1]], [[0, 0], [1, 0], [2, 1e-8]]],
])
def test_bad_material(coords):
    with pytest.raises(ValueError, match='material'):
        build_usd_cloth_layout(_sheet(), coords, [])
