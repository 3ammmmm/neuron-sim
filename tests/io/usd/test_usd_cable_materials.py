import numpy as np
import pytest
from numpy.testing import assert_array_equal as exact

from neuron_sim.io.usd.usd_cable_materials import parse_usd_cable_materials
from neuron_sim.cable.core.cable_anisotropic_bending import reference as cable_anisotropic_bending
from neuron_sim.cable.core.cable_frame_transport import reference as cable_frame_transport
from neuron_sim.cable.core.cable_twist import reference as cable_twist

HEADER = '#usda 1.0\n'
CORNER = '(0,0,0), (1,0,0), (1,1,0)'
LINE = '(0,0,0), (1,0,0), (2,0,0)'
HALF = np.sqrt(0.5)


def prim(points=CORNER, counts='3', axis='(0,1,0)', bend='(2,8)', extra=''):
    return f'''def BasisCurves "Cable" {{
        uniform token type = "linear"
        uniform token wrap = "nonperiodic"
        point3f[] points = [{points}]
        int[] curveVertexCounts = [{counts}]
        custom vector3f cable:principalAxis = {axis}
        custom float2 cable:bendingStiffness = {bend}
        custom float cable:torsionStiffness = 4
        {extra}
    }}'''


def load(**kwargs):
    table, = parse_usd_cable_materials(HEADER + prim(**kwargs))
    return table


def check(actual, expected):
    assert actual.dtype == np.float32
    reference = np.asarray(expected, dtype=np.float64)
    assert actual.shape == reference.shape
    ratio = np.abs(actual.astype(float) - reference) / (16 * np.finfo(np.float32).eps * (1 + np.abs(reference)))
    assert np.max(ratio) <= 1, (actual, reference, ratio)


def transport(table):
    return cable_frame_transport.run(table.position[None], table.edges, table.initial, table.spin)


def bend_response(table):
    return cable_anisotropic_bending.assemble(table.position[None], table.edges, table.frame, table.stiffness)


def test_spatial_chain():
    table = load(points=CORNER + ', (1,1,1)', counts='4')
    frames = transport(table)
    exact(frames.frame_valid, [[True, True, True]])
    exact(frames.hinge_valid, [[False, True, True, False]])
    check(frames.director[0], [[0, 1, 0], [-1, 0, 0], [-1, 0, 0]])
    check(frames.binormal[0], [[0, 0, 1], [0, 0, 1], [0, -1, 0]])
    check(frames.twist[0], [0, 0, 0, 0])
    check(table.frame[1:3], [[[-HALF, HALF, 0], [0, 0, 1]], [[-1, 0, 0], [0, -HALF, HALF]]])
    exact(table.frame[[0, 3]], 0)
    result = bend_response(table)
    exact(result.hinge_valid, [[False, True, True, False]])
    check(result.curvature[0], [[0, 0], [2 * HALF, 0], [0, 2 * HALF], [0, 0]])
    check(result.energy[0], [0, 2, 8, 0])
    check(result.node_force[0], [[0, -2, 0], [-2, 2, -8], [2, -8, 8], [0, 8, 0]])


@pytest.mark.parametrize('axis, stiffness, energy, curvature', [
    ('(0,1,0)', '(2,8)', 2, [2 * HALF, 0]),
    ('(0,0,1)', '(2,8)', 8, [0, -2 * HALF]),
    ('(0,0,1)', '(8,2)', 2, [0, -2 * HALF]),
    ('(0,-3,0)', '(2,8)', 2, [-2 * HALF, 0]),
    ('(2,3,0)', '(0,8)', 0, [2 * HALF, 0]),
])
def test_axis_exchange(axis, stiffness, energy, curvature):
    result = bend_response(load(axis=axis, bend=stiffness))
    check(result.curvature[0, 1], curvature)
    check(result.energy[0], [0, energy, 0])
    check(result.node_force[0], [[0, -energy, 0], [-energy, energy, 0], [energy, 0, 0]])


def test_sparse_overrides_multiple_curves():
    table = load(points=CORNER + ', ' + LINE, counts='3,3', extra='''
        int[] cable:segmentIndices = [3, 0]
        float2[] cable:segment:bendingStiffness = [(6,4), (10,0)]
        float[] cable:segment:torsionStiffness = [0, 10]
        float cable:initialTwist = 0.25
        float[] cable:segment:initialTwist = [-0.5, -0.25]
    ''')
    assert table.path == '/Cable'
    for indices in (table.curve, table.segment, table.edges):
        assert indices.dtype == np.int32
    exact(table.curve, [0, 0, 1, 1])
    exact(table.segment, [0, 1, 0, 1])
    exact(table.edges, [[0, 1], [1, 2], [3, 4], [4, 5]])
    exact(table.bending_stiffness, [[10, 0], [2, 8], [2, 8], [6, 4]])
    exact(table.torsion_stiffness, [10, 4, 4, 0])
    exact(table.stiffness, [[0, 0], [6, 4], [0, 0], [0, 0], [4, 6], [0, 0]])
    exact(table.twist_stiffness, [0, 7, 0, 0, 2, 0])
    exact(table.initial_twist, [-0.25, 0.25, 0.25, -0.5])
    frames = transport(table)
    check(frames.twist[0], [0, 0.5, 0, 0, -0.75, 0])
    response = cable_twist.run(table.position[None], table.edges, frames.director, 0,
                               table.twist_stiffness, 0, 1, 0)
    check(response.edge_torque[0], [3.5, -3.5, -1.5, 1.5])
    check(bend_response(table).energy[0], [0, 6, 0, 0, 0, 0])


def test_axis_override_and_spin_are_composed_once():
    table = load(points=LINE + ',(3,0,0)', counts='4', extra='''
        int[] cable:segmentIndices = [1]
        vector3f[] cable:segment:principalAxis = [(0,0,-2)]
        float[] cable:segment:initialTwist = [0.25]
    ''')
    check(table.spin, [0, 0.25 - np.pi / 2, 0])
    frames = transport(table)
    check(frames.director[0], [[0, 1, 0], [0, np.sin(0.25), -np.cos(0.25)], [0, 1, 0]])
    check(frames.twist[0], [0, 0.25 - np.pi / 2, np.pi / 2 - 0.25, 0])


def test_reordered_edges_and_wrapped_phase():
    table = load(extra='float[] cable:segment:initialTwist = [3, -3]')
    position = np.broadcast_to(table.position, (7, 3, 3))
    edges = table.edges[::-1]
    frames = cable_frame_transport.run(position, edges, table.initial, table.spin[::-1])
    check(frames.twist, [[0, 2 * np.pi - 6, 0]] * 7)
    check(table.frame[1], [[HALF, -HALF, 0], [0, 0, -1]])
    result = cable_anisotropic_bending.assemble(position, edges, table.frame, table.stiffness)
    check(result.curvature[:, 1], [[-2 * HALF, 0]] * 7)
    check(result.energy, [[0, 2, 0]] * 7)


def test_twisted_corner():
    table = load(extra='float cable:initialTwist = 0.5')
    cosine, sine = np.cos(0.5), np.sin(0.5)
    result = bend_response(table)
    check(result.curvature[0, 1], [2 * HALF * cosine, -2 * HALF * sine])
    check(result.energy[0], [0, 2 * cosine**2 + 8 * sine**2, 0])


@pytest.mark.parametrize('reverse', [False, True])
def test_directed_order(reverse):
    points = '(2,0,0),(1,0,0),(0,0,0)' if reverse else LINE
    angles = '-0.75, -0.25' if reverse else '0.25, 0.75'
    table = load(points=points, extra=f'float[] cable:segment:initialTwist = [{angles}]')
    frames = transport(table)
    sign = -1 if reverse else 1
    angles = np.array([0.75, 0.25] if reverse else [0.25, 0.75])
    check(frames.tangent[0], [[sign, 0, 0]] * 2)
    check(frames.director[0], np.column_stack((np.zeros(2), np.cos(angles), np.sin(angles))))
    check(frames.twist[0], [0, 0.5, 0])
    check(table.frame[1], [[0, np.cos(0.5), np.sin(0.5)], [0, -sign * np.sin(0.5), sign * np.cos(0.5)]])


def test_nested_transform_and_paths():
    scene = HEADER + 'def Xform "A" {' + prim(axis='(0,1,1)', extra='''
        float3 xformOp:scale = (1,3,4)
        uniform token[] xformOpOrder = ["xformOp:scale"]
    ''') + '''
        double3 xformOp:translate = (10,20,30)
        float3 xformOp:rotateXYZ = (0,0,90)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
    } def Scope "B" {''' + prim() + '}'
    first, second = parse_usd_cable_materials(scene)
    assert [first.path, second.path] == ['/A/Cable', '/B/Cable']
    check(first.position, [[10, 20, 30], [10, 21, 30], [7, 21, 30]])
    check(first.initial, [[-0.6, 0, 0.8]])
    check(transport(first).director[0], [[-0.6, 0, 0.8], [0, -0.6, 0.8]])
    check(bend_response(first).energy[0], [0, 5.84, 0])
    exact(second.position, [[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    exact(second.initial, [[0, 1, 0]])


def test_usd_row_matrix_and_one_edge_chains():
    table = load(points=LINE + ',(3,0,0)', counts='2,2', extra='''
        matrix4d xformOp:transform = ((0,1,0,0), (0,0,1,0), (1,0,0,0), (4,5,6,1))
        token[] xformOpOrder = ["xformOp:transform"]
        vector3f[] cable:segment:principalAxis = [(0,1,0), (0,0,1)]
    ''')
    exact(table.position, [[4, 5, 6], [4, 6, 6], [4, 7, 6], [4, 8, 6]])
    exact(table.initial, [[0, 0, 1], [1, 0, 0]])
    exact(table.frame, 0)
    exact(bend_response(table).node_force, 0)


@pytest.mark.parametrize('kwargs, message', [
    ({'axis': '(0,0,0)'}, 'principalAxis'),
    ({'axis': '(-3,0,0)'}, 'parallel'),
    ({'axis': '(1,2)'}, 'principalAxis'),
    ({'axis': '(1,2,3,4)'}, 'principalAxis'),
    ({'axis': '(nan,1,0)'}, 'principalAxis'),
    ({'bend': '(1,2,3)'}, 'bendingStiffness'),
    ({'bend': '(-1,2)'}, 'nonnegative'),
    ({'counts': '2,1'}, 'curveVertexCounts'),
    ({'counts': '4'}, 'curveVertexCounts'),
    ({'points': '(0,0,0),(1,0,0),(1,0,0)'}, 'segment length'),
    ({'points': '(0,0,0),(1,0,0),(0,0,0)'}, 'reversal'),
    ({'extra': 'float cable:initialTwist = 1e55'}, 'initialTwist'),
    ({'extra': 'float2 cable:initialTwist = (0,1)'}, 'wrong type'),
    ({'extra': 'float[] cable:segment:initialTwist = [1]'}, 'initialTwist'),
    ({'extra': 'float[] cable:segment:torsionStiffness = [1,-2]'}, 'nonnegative'),
    ({'extra': 'vector3f[] cable:segment:principalAxis = [(0,1,0),(0,1,0)]'}, 'parallel'),
    ({'extra': 'int[] cable:segmentIndices = [1,1]'}, 'duplicate'),
    ({'extra': 'int[] cable:segmentIndices = [-1]'}, 'out-of-range'),
    ({'extra': 'int[] cable:segmentIndices = [2]'}, 'out-of-range'),
    ({'extra': 'int[] cable:segmentIndices = [0]'}, 'without overrides'),
    ({'extra': 'float cable:torsionStiffness = 2'}, 'duplicate'),
    ({'extra': 'float3 xformOp:scale = (1,1,1)'}, 'xformOpOrder'),
    ({'extra': 'float3 xformOp:scale = (1,0,1) token[] xformOpOrder = ["xformOp:scale"]'}, 'affine'),
])
def test_invalid_inputs(kwargs, message):
    with pytest.raises(ValueError, match=message):
        load(**kwargs)


def test_missing_stiffness():
    with pytest.raises(ValueError, match='missing.*torsionStiffness'):
        parse_usd_cable_materials(HEADER + prim().replace('custom float cable:torsionStiffness = 4', ''))


@pytest.mark.parametrize('before, after', [('linear', 'cubic'), ('nonperiodic', 'periodic')])
def test_unsupported_topology(before, after):
    with pytest.raises(NotImplementedError, match='linear nonperiodic'):
        parse_usd_cable_materials(HEADER + prim().replace(before, after))
