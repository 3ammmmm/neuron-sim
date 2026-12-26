"""Independent topology and reference-volume checks for USDA TetMesh."""

from itertools import permutations

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.io.usd_geometry.usd_tet_layout import parse_usd_tet_layout
from neuron_sim.fem.core.fem_green_strain.reference import fem_green_strain
from neuron_sim.fem.core.fem_tet_deformation import run

HEADER = '#usda 1.0\n'
POINTS = 'point3f[] points = [(0,0,0), (2,0,0), (0,3,0), (0,0,1), (0,0,-2)]'
PAIR = f'''def TetMesh "Body" {{
    custom uniform int[] materialIds = [17, 2,]; // per original row
    int4[] tetVertexIndices = [(0,1,2,3), (0,1,2,4),]
    {POINTS}
}}'''
SURFACE = '''def Mesh "Skin" {
    point3f[] points = [(0,0,0), (1,0,0), (0,1,0), (0,0,1)]
    int[] faceVertexCounts = [3,3,3,3]
    int[] faceVertexIndices = [0,2,1, 0,1,3, 0,3,2, 1,2,3]
}'''


def test_shared_face_sources_and_materials():
    layout = parse_usd_tet_layout(HEADER + PAIR)
    assert layout.points.dtype == np.float32
    assert layout.tets.dtype == layout.material_ids.dtype == np.int32
    assert_array_equal(layout.points, [[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1], [0, 0, -2]])
    assert_array_equal(layout.tets, [[0, 1, 2, 3], [0, 2, 1, 4]])
    assert layout.tet_sources == (('/Body', 0), ('/Body', 1))
    assert_array_equal(layout.material_ids, [17, 2])
    assert list(layout.partitions) == [17, 2]
    assert_array_equal(layout.partitions[17], [0])
    assert_array_equal(layout.partitions[2], [1])
    expected = {
        (0, 1, 3): (0, 2), (0, 2, 3): (0, 1), (1, 2, 3): (0, 0),
        (0, 1, 4): (1, 2), (0, 2, 4): (1, 1), (1, 2, 4): (1, 0),
    }
    assert layout.faces.shape == (6, 3)
    for face, owner, opposite in zip(layout.faces, layout.owner, layout.opposite, strict=True):
        assert expected.pop(tuple(sorted(face))) == (owner, opposite)
        triangle = layout.points[face].astype(np.float64)
        assert np.linalg.det(triangle - layout.points[opposite]) > 0
    assert not expected


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_fem_reference(dtype):
    layout = parse_usd_tet_layout(HEADER + PAIR)
    reference = layout.points.astype(dtype)
    gradient, volume, ratio = run(reference, layout.tets, reference[None])
    assert_array_equal(volume, [1, 2])
    assert_array_equal(ratio, [[1, 1]])
    assert_array_equal(fem_green_strain(gradient, volume > 0), np.zeros((1, 2, 3, 3)))


@pytest.mark.parametrize('order', list(permutations(range(4))))
def test_winding(order):
    text = f'def TetMesh "T" {{ {POINTS} int4[] tetVertexIndices = [{order}] }}'
    layout = parse_usd_tet_layout(HEADER + text)
    inversions = sum(left > right for index, left in enumerate(order) for right in order[index + 1:])
    expected = list(order)
    if inversions % 2:
        expected[1], expected[2] = expected[2], expected[1]
    assert_array_equal(layout.tets, [expected])
    assert_array_equal(layout.node_map['/T'], [0, 1, 2, 3, 4])
    assert_array_equal(layout.material_ids, [0])
    assert_array_equal(layout.partitions[0], [0])
    assert layout.faces.shape == (4, 3)


def test_local_indices_and_sparse_partitions():
    text = HEADER + SURFACE + f'def Scope "Z" {{ {PAIR} }} def Xform "A" {{ {PAIR} }}'
    layout = parse_usd_tet_layout(text)
    assert_array_equal(layout.node_map['/Z/Body'], range(5))
    assert_array_equal(layout.node_map['/A/Body'], range(5, 10))
    assert_array_equal(layout.tets[2:], [[5, 6, 7, 8], [5, 7, 6, 9]])
    assert layout.tet_sources == (('/Z/Body', 0), ('/Z/Body', 1), ('/A/Body', 0), ('/A/Body', 1))
    assert_array_equal(layout.partitions[17], [0, 2])
    assert_array_equal(layout.partitions[2], [1, 3])
    assert layout.faces.shape == (12, 3)
    assert_array_equal(layout.faces // 5, np.repeat((layout.owner // 2)[:, None], 3, axis=1))
    assert_array_equal(layout.opposite // 5, layout.owner // 2)
    assert_array_equal(layout.points[:5], layout.points[5:])


def test_closed_triangle_mesh_is_not_a_tet():
    with pytest.raises(ValueError, match='explicit TetMesh'):
        parse_usd_tet_layout(HEADER + SURFACE)


def test_nonmanifold_face():
    points = POINTS[:-1] + ', (0,0,3)]'
    rows = 'int4[] tetVertexIndices = [(0,1,2,3), (0,1,2,4), (0,1,2,5)]'
    with pytest.raises(ValueError, match='nonmanifold face'):
        parse_usd_tet_layout(HEADER + f'def TetMesh "T" {{ {points} {rows} }}')


@pytest.mark.parametrize(('old', 'new', 'error'), [
    ('(0,1,2,4)', '(0,1,1,4)', r'/Body: tetVertexIndices\[1\] repeated node'),
    ('(0,1,2,4)', '(0,1,2,-1)', r'/Body: tetVertexIndices\[1\] out of range'),
    ('(0,1,2,4)', '(0,1,2,5)', 'out of range'),
    ('(0,1,2,4)', '(0,1,2,4294967300)', 'out of range'),
    ('(0,0,-2)', '(1,1,0)', r'/Body: tetVertexIndices\[1\] zero'),
    ('(0,0,-2)', '(0,0,0)', 'zero'),
    ('(0,0,-2)', '(1e40,0,-2)', 'finite'),
    ('(0,0,-2)', '(nan,0,-2)', 'finite'),
    ('(0,1,2,4)', '(0,1,2,4.0)', 'integers'),
    ('(0,1,2,4)', '(0,1,2)', 'expected'),
    ('(0,1,2,4)', '(0,1,2,3,4)', 'expected'),
    ('int4[]', 'int[]', 'invalid type'),
    ('[17, 2,]', '[17]', 'materialIds'),
    ('[17, 2,]', '[17,-1]', 'materialIds'),
    ('[17, 2,]', '[17,2147483648]', 'materialIds'),
    ('[17, 2,]', '[17,2.5]', 'integers'),
    (POINTS, '', 'missing or empty points'),
    (POINTS, POINTS + ' ' + POINTS, 'duplicate declaration'),
    ('[(0,1,2,3), (0,1,2,4),]', '[]', 'empty tetVertexIndices'),
    ('}', '', 'end of input'),
])
def test_invalid_data(old, new, error):
    with pytest.raises(ValueError, match=error):
        parse_usd_tet_layout(HEADER + PAIR.replace(old, new))


def test_out_of_range_cannot_borrow_from_next_prim():
    first = PAIR.replace('(0,1,2,4)', '(0,1,2,5)')
    with pytest.raises(ValueError, match='/Body: .*out of range'):
        parse_usd_tet_layout(HEADER + first + PAIR.replace('Body', 'Other'))


@pytest.mark.parametrize('source', [
    b'PXR-USDC', HEADER + PAIR.replace('points', 'points.timeSamples'),
    HEADER + 'def Xform "X" { double3 xformOp:translate = (0,0,1) ' + PAIR + ' }',
    HEADER + 'def Cube "Box" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) { ' + PAIR + ' }',
    HEADER + PAIR.replace('{', '{ double3 xformOp:translate = (0,0,1)', 1),
    HEADER + '(upAxis = "Y")\n' + PAIR,
    HEADER + '(metersPerUnit = 0.01)\n' + PAIR,
    HEADER + '(customLayerData = {})\n' + PAIR,
])
def test_unsupported(source):
    with pytest.raises(NotImplementedError):
        parse_usd_tet_layout(source)


RIGID = '''def PhysicsScene "Physics" { vector3f physics:gravityDirection = (0, 0, -1) }
def Cube "Box" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI"]
)
{
    double size = 0.1
    float physics:mass = 1
    double3 xformOp:translate = (0, 0, 0.5)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
def Points "Water" { point3f[] points = [(0,0,1)] float[] widths = [0.1] (interpolation = "constant") }
'''


def test_a_stage_with_rigid_bodies_points_and_meshes_reads_its_tet_meshes():
    metadata = '(\n    upAxis = "Z"\n    metersPerUnit = 1\n    kilogramsPerUnit = 1\n    defaultPrim = "World"\n)\n'
    text = HEADER + metadata + RIGID + SURFACE + f'def Xform "World" {{ {PAIR} }}'
    layout = parse_usd_tet_layout(text)
    assert layout.tet_sources == (('/World/Body', 0), ('/World/Body', 1))
    assert_array_equal(layout.node_map['/World/Body'], range(5))
    assert_array_equal(layout.points, [[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1], [0, 0, -2]])
    assert layout.faces.shape == (6, 3)
