"""One USDA stage with rigid bodies, a TetMesh, a Points prim, a BasisCurves prim and a Mesh: every ns.usd
reader reads its own prims and skips the others."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim.usd as usd
from neuron_sim.errors import UnsupportedModelError

HEADER = '#usda 1.0\n'
LAYER = '''(
    upAxis = "Z"
    metersPerUnit = 1
    kilogramsPerUnit = 1
    defaultPrim = "Soft"
    timeCodesPerSecond = 60
)
'''
SCENE = '''def PhysicsScene "Physics" {
    vector3f physics:gravityDirection = (0, 0, -1)
    float physics:gravityMagnitude = 9.81
    int physics:timeStepsPerSecond = 500
}
'''
BOX = '''def Cube "Box" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI"]
)
{
    double size = 0.2
    float physics:mass = 1
    double3 xformOp:translate = (0, 0, 0.5)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
'''
TETS = '''def Xform "Soft" {
    def TetMesh "Block" {
        custom uniform int[] materialIds = [0, 0]
        int4[] tetVertexIndices = [(0,1,2,3), (0,1,2,4)]
        point3f[] points = [(0,0,1), (0.25,0,1), (0,0.5,1), (0,0,1.125), (0,0,0.75)]
    }
}
'''
POINTS = '''def Points "Water" {
    point3f[] points = [(0.5,0,1), (0.5,0.0625,1)]
    float[] widths = [0.0625] (interpolation = "constant")
}
'''
CURVES = '''def BasisCurves "Rope" {
    uniform token type = "linear"
    int[] curveVertexCounts = [3]
    point3f[] points = [(0,1,1), (0.5,1,1), (1,1,1)]
    float[] widths = [0.02] (interpolation = "constant")
}
'''
MESH = '''def Mesh "Panel" {
    point3f[] points = [(0,0,2), (1,0,2), (0,1,2)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0,1,2]
}
'''
STAGE = HEADER + LAYER + SCENE + BOX + TETS + POINTS + CURVES


def test_compile_reads_the_rigid_body_and_skips_the_deformable_prims():
    model = usd.compile(STAGE)
    assert model.nbody == 2                                  # world and the box
    assert model.njnt == 1                                   # the box is free
    np.testing.assert_allclose(model.body_pos[1], [0, 0, 0.5])


def test_compile_skips_a_plain_mesh():
    model, expected = usd.compile(STAGE + MESH), usd.compile(STAGE)
    assert (model.nbody, model.njnt, model.ngeom) == (expected.nbody, expected.njnt, expected.ngeom)
    np.testing.assert_array_equal(model.body_pos, expected.body_pos)


def test_compile_refuses_schemas_on_a_mesh():
    collider = 'def Mesh "Panel" (prepend apiSchemas = ["PhysicsCollisionAPI"]) {'
    stage = STAGE + MESH.replace('def Mesh "Panel" {', collider)
    with pytest.raises(UnsupportedModelError, match='Panel'):
        usd.compile(stage)


def test_tet_meshes_reads_the_tet_mesh_of_the_stage():
    layout = usd.tet_meshes(STAGE + MESH)
    assert layout.tet_sources == (('/Soft/Block', 0), ('/Soft/Block', 1))
    assert layout.points.shape == (5, 3)
    assert_array_equal(layout.node_map['/Soft/Block'], range(5))


def test_particles_reads_the_points_of_the_stage():
    water, = usd.particles(STAGE + MESH)
    assert water.path == '/Water'
    np.testing.assert_array_equal(water.position, [[0.5, 0, 1], [0.5, 0.0625, 1]])  # metres, metersPerUnit = 1
    np.testing.assert_array_equal(water.widths, [0.0625, 0.0625])


def test_curves_and_meshes_read_their_prims_of_the_stage():
    rope, = usd.curves(STAGE + MESH)
    assert rope.path == '/Rope'
    assert_array_equal(rope.edges, [[0, 1], [1, 2]])
    panel, = usd.meshes(STAGE + MESH)
    assert panel.path == '/Panel'
    assert_array_equal(panel.triangles, [[0, 1, 2]])


@pytest.mark.parametrize('reader', [usd.tet_meshes, usd.particles, usd.curves, usd.meshes])
def test_a_prim_under_a_transformed_body_is_refused_not_dropped(reader):
    inner = {usd.tet_meshes: TETS, usd.particles: POINTS, usd.curves: CURVES, usd.meshes: MESH}[reader]
    body = BOX.replace('uniform token[] xformOpOrder = ["xformOp:translate"]',
                       'uniform token[] xformOpOrder = ["xformOp:translate"]\n' + inner)
    with pytest.raises(UnsupportedModelError, match='inside a Cube'):
        reader(HEADER + LAYER + SCENE + body)


@pytest.mark.parametrize('reader', [usd.tet_meshes, usd.particles, usd.curves, usd.meshes])
def test_a_y_up_stage_is_refused_by_the_deformable_readers(reader):
    with pytest.raises(UnsupportedModelError, match='upAxis'):
        reader(STAGE.replace('upAxis = "Z"', 'upAxis = "Y"') + MESH)


@pytest.mark.parametrize('reader', [usd.tet_meshes, usd.curves, usd.meshes])
def test_readers_of_authored_units_refuse_another_unit(reader):
    with pytest.raises(UnsupportedModelError, match='metersPerUnit'):
        reader(STAGE.replace('metersPerUnit = 1', 'metersPerUnit = 0.01') + MESH)


def test_particles_convert_with_the_stage_unit():
    water, = usd.particles(STAGE.replace('metersPerUnit = 1', 'metersPerUnit = 0.5'))
    np.testing.assert_allclose(water.position, [[0.25, 0, 0.5], [0.25, 0.03125, 0.5]])


def test_compile_refuses_schemas_on_a_deformable_prim():
    stage = STAGE.replace('def Points "Water" {', 'def Points "Water" (prepend apiSchemas = ["PhysicsCollisionAPI"]) {')
    with pytest.raises(UnsupportedModelError, match='Water'):
        usd.compile(stage)
