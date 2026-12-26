"""Hand-computed directed cable graphs for static linear USDA curves."""

import numpy as np
import pytest

from neuron_sim.cable.core.cable_bending_geometry import reference as cable_bending_geometry
from neuron_sim.io.usd_geometry.usd_linear_curves import parse_usda_linear_curves

HEADER = '#usda 1.0\n'
PAIR = '''def BasisCurves "Wire" {
    uniform token type = "linear"
    int[] curveVertexCounts = [3, 4]
    point3f[] points = [(0,0,0), (3,0,0), (3,4,0), # coincident ends, distinct nodes
                        (3,4,0), (3,4,-12), (3,9,-12), (3,9,0),]
    float[] widths = [2,4,6,8,10,12,14]
}'''
LOOPS = PAIR.replace('uniform token type', 'uniform token wrap="periodic"; uniform token type')
POINTS = [[0, 0, 0], [3, 0, 0], [3, 4, 0], [3, 4, 0], [3, 4, -12], [3, 9, -12], [3, 9, 0]]


def test_open_separate_cables():
    graph, = parse_usda_linear_curves(HEADER + PAIR)
    assert (graph.name, graph.path, graph.wrap) == ('Wire', '/Wire', 'nonperiodic')
    assert graph.points.dtype == graph.radius.dtype == graph.edge_length.dtype == np.float32
    assert graph.edges.dtype == graph.curve_vertex_counts.dtype == np.int32
    np.testing.assert_array_equal(graph.curve_vertex_counts, [3, 4])
    np.testing.assert_array_equal(graph.points, POINTS)
    np.testing.assert_array_equal(graph.edges, [[0, 1], [1, 2], [3, 4], [4, 5], [5, 6]])
    np.testing.assert_array_equal(graph.edge_length, [3, 4, 12, 5, 12])
    np.testing.assert_array_equal(graph.radius, [1, 2, 3, 4, 5, 6, 7])
    geometry = cable_bending_geometry.run(graph.points[None], graph.edges)
    np.testing.assert_array_equal(geometry.direction_valid, [[False, True, False, False, True, True, False]])


def test_periodic_closes_each_curve():
    graph, = parse_usda_linear_curves(HEADER + LOOPS)
    assert graph.wrap == 'periodic'
    np.testing.assert_array_equal(graph.points, POINTS)
    np.testing.assert_array_equal(graph.edges, [[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 6], [6, 3]])
    np.testing.assert_array_equal(graph.edge_length, [3, 4, 5, 12, 5, 12, 5])
    np.testing.assert_array_equal(graph.radius[graph.edges],
                                  [[1, 2], [2, 3], [3, 1], [4, 5], [5, 6], [6, 7], [7, 4]])


@pytest.mark.parametrize(('points', 'widths', 'lengths', 'radii', 'tangents'), [
    ('(0,0,0),(0,0,2),(0,-3,2)', '2,4,8', [2, 3], [1, 2, 4], [[0, 0, 1], [0, -1, 0]]),
    ('(0,-3,2),(0,0,2),(0,0,0)', '8,4,2', [3, 2], [4, 2, 1], [[0, 1, 0], [0, 0, -1]]),
])
def test_direction(points, widths, lengths, radii, tangents):
    graph, = parse_usda_linear_curves(HEADER + f'''def BasisCurves "Path" {{
        point3f[] points = [{points}]
        float[] widths = [{widths}] (interpolation = "vertex")
        int[] curveVertexCounts = [3]
        uniform token basis = "bezier"
        uniform token type = "linear"
        uniform token wrap = "nonperiodic"
    }}''')
    np.testing.assert_array_equal(graph.edges, [[0, 1], [1, 2]])
    np.testing.assert_array_equal(graph.edge_length, lengths)
    np.testing.assert_array_equal(graph.radius, radii)
    geometry = cable_bending_geometry.run(graph.points[None], graph.edges)
    np.testing.assert_array_equal(geometry.tangent[0], tangents)


@pytest.mark.parametrize('source', [PAIR, LOOPS])
@pytest.mark.parametrize(('mode', 'widths', 'radii'), [
    ('constant', '2.5e-1,', [0.125] * 7),
    ('uniform', '1, 3', [0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 1.5]),
    ('vertex', '0,1,2,3,4,5,6', [0, 0.5, 1, 1.5, 2, 2.5, 3]),
    ('varying', '6,5,4,3,2,1,0', [3, 2.5, 2, 1.5, 1, 0.5, 0]),
])
def test_width_interpolation(source, mode, widths, radii):
    source = source.replace('[2,4,6,8,10,12,14]', f'[{widths}] (\n interpolation = "{mode}"\n)')
    graph, = parse_usda_linear_curves(HEADER + source)
    np.testing.assert_array_equal(graph.radius, radii)


def test_separate_prims_local_indices():
    graphs = parse_usda_linear_curves(HEADER + f'def Scope "Group" {{ def Xform "A" {{ {LOOPS} }} {PAIR} }}')
    assert [graph.path for graph in graphs] == ['/Group/A/Wire', '/Group/Wire']
    first, second = graphs
    first.radius[0] = first.points[0, 0] = first.edges[0, 0] = 99
    np.testing.assert_array_equal(second.points, POINTS)
    np.testing.assert_array_equal(second.edges[0], [0, 1])
    assert second.radius[0] == 1


def test_zero_length_and_minimal_open_curve():
    source = PAIR.replace('[3, 4]', '[2,2,3]')
    graph, = parse_usda_linear_curves(HEADER + source)
    np.testing.assert_array_equal(graph.edges, [[0, 1], [2, 3], [4, 5], [5, 6]])
    np.testing.assert_array_equal(graph.edge_length, [3, 0, 5, 12])


def test_diagonal_length_and_fractional_diameter():
    graph, = parse_usda_linear_curves(HEADER + '''def BasisCurves "Diagonal" {
        uniform token type = "linear"
        int[] curveVertexCounts = [2]
        point3f[] points = [(-1,2,3), (0,1,4)]
        float[] widths = [.2, .6]
    }''')
    actual = np.concatenate((graph.edge_length, graph.radius)).astype(np.float64)
    reference = np.array([np.sqrt(3), 0.1, 0.3])
    bound = 16 * np.finfo(np.float32).eps * (np.abs(reference) + 1)
    assert np.all(np.abs(actual - reference) <= bound)


@pytest.mark.parametrize('counts', ['0,7', '1,6', '3,-1,5', '3,3', '3,5', '3.0,4', '', '4294967303'])
@pytest.mark.parametrize('source', [PAIR, LOOPS])
def test_invalid_counts_reject_whole_document(counts, source):
    bad = source.replace('Wire', 'Broken').replace('3, 4]', counts + ']')
    with pytest.raises(ValueError, match='curveVertexCounts'):
        parse_usda_linear_curves(HEADER + PAIR + bad)


@pytest.mark.parametrize('widths', [
    '[]', '[1]', '[1,2]', '[1,2,3,4,5,6,7,8]', '[1,2] (interpolation="constant")',
    '[1] (interpolation="uniform")', '[1,2] (interpolation="vertex")',
    '[-1,2,3,4,5,6,7]', '[nan,2,3,4,5,6,7]', '[1e50,2,3,4,5,6,7]',
])
def test_invalid_widths(widths):
    with pytest.raises(ValueError, match='widths'):
        parse_usda_linear_curves(HEADER + PAIR.replace('[2,4,6,8,10,12,14]', widths))


@pytest.mark.parametrize(('old', 'new', 'match'), [
    ('"linear"', '"cubic"', 'linear'),
    ('uniform token type = "linear"', '', 'linear'),
    ('"periodic"', '"pinned"', 'wrap'),
    ('12,14]', '12,14] (interpolation="faceVarying")', 'interpolation'),
    ('points =', 'points.timeSamples =', 'animation'),
])
def test_unsupported(old, new, match):
    with pytest.raises(NotImplementedError, match=match):
        parse_usda_linear_curves(HEADER + LOOPS.replace(old, new))


@pytest.mark.parametrize('source', [
    PAIR, HEADER + PAIR[:-1], HEADER + PAIR + PAIR,
    HEADER + PAIR.replace('(0,0,0)', '(0,0)'),
    HEADER + PAIR.replace('(0,0,0)', '(0,0,1e50)'),
    HEADER + PAIR.replace('(0,0,0), (3,0,0)', '(3e38,0,0), (-3e38,0,0)'),
    HEADER + PAIR.replace('float[]', 'int[]'),
    HEADER + PAIR.replace('}', 'int[] curveVertexCounts = [7]}'),
    HEADER + PAIR.split('float[]')[0] + '}',
])
def test_malformed(source):
    with pytest.raises(ValueError):
        parse_usda_linear_curves(source)
