"""Hand-authored local geometry and rejection cases for the USDA subset."""

import numpy as np
import pytest

from neuron_sim.io.usd_geometry.usda_mesh import parse_usda_meshes

HEADER = '#usda 1.0\n'
PANEL = '''def Mesh "Panel" {
    point3f[] points = [(-1.25,0,2), (0,0,0), (1,0,0), (0,3,0)]
    int[] faceVertexCounts = [3,3]
    int[] faceVertexIndices = [2,0,1, 2,3,0]
}'''
SMALL = '''def Mesh "Panel" {
    int[] faceVertexIndices = [1,2,0]
    int[] faceVertexCounts = [3]
    point3f[] points = [(4,5,6),(7,8,9),(10,11,12)]
}'''


@pytest.mark.parametrize('source', [PANEL, '''
    # references = @ignore@; xformOp:translate; } ]
    def Mesh "Panel"{
        uniform int [ ] faceVertexCounts=[ 3, # first
            3, ];
        int[] faceVertexIndices = [2, 0, 1,
            2, 3, 0,]
        point3f [] points=[
            (-.125E+1, .0, 2.), // point zero
            (0, -0., 0e2), (1e0,0,0),
            (0, 30e-1, 0),
        ]
    } # end
'''])
def test_local_geometry_and_winding(source):
    mesh, = parse_usda_meshes(HEADER + source)
    assert (mesh.name, mesh.path) == ('Panel', '/Panel')
    assert mesh.points.dtype == np.float32
    assert mesh.triangles.dtype == np.int32
    np.testing.assert_array_equal(mesh.points, [[-1.25, 0, 2], [0, 0, 0], [1, 0, 0], [0, 3, 0]])
    np.testing.assert_array_equal(mesh.triangles, [[2, 0, 1], [2, 3, 0]])


def test_same_name_distinct_paths_and_local_arrays():
    source = f'def Xform "Root" {{ def Scope "Left" {{ {PANEL} }} def Xform "Right" {{ {SMALL} }} }}'
    left, right = parse_usda_meshes(HEADER + source)
    assert (left.name, left.path) == ('Panel', '/Root/Left/Panel')
    assert (right.name, right.path) == ('Panel', '/Root/Right/Panel')
    np.testing.assert_array_equal(left.triangles, [[2, 0, 1], [2, 3, 0]])
    left.points[0] = 99
    left.triangles[0] = 0
    np.testing.assert_array_equal(right.points, [[4, 5, 6], [7, 8, 9], [10, 11, 12]])
    np.testing.assert_array_equal(right.triangles, [[1, 2, 0]])


def test_nested_mesh_declaration_order_and_scope():
    outer, inner = parse_usda_meshes(HEADER + PANEL[:-1] + SMALL + '}')
    assert [outer.path, inner.path] == ['/Panel', '/Panel/Panel']
    np.testing.assert_array_equal(outer.triangles, [[2, 0, 1], [2, 3, 0]])
    np.testing.assert_array_equal(inner.triangles, [[1, 2, 0]])


def test_invalid_later_mesh_cannot_borrow_vertices():
    second = SMALL.replace('Panel', 'Other').replace('1,2,0', '1,3,0')
    with pytest.raises(ValueError, match='/Other.*out of range'):
        parse_usda_meshes(HEADER + PANEL + second)


@pytest.mark.parametrize(('old', 'new', 'reason'), [
    ('[3]', '[3,3]', 'length'),
    ('[3]', '[]', 'length'),
    ('[1,2,0]', '[1,2]', 'length'),
    ('[1,2,0]', '[1,2,0,1]', 'length'),
    ('[1,2,0]', '[1,2,-1]', 'out of range'),
    ('[1,2,0]', '[1,2,4294967296]', 'out of range'),
    ('[1,2,0]', '[1.0,2,0]', 'integers'),
    ('[3]', '[3e0]', 'integers'),
    ('int[] faceVertexCounts', 'point3f[] faceVertexCounts', 'type'),
    ('int[] faceVertexIndices', 'float[] faceVertexIndices', 'type'),
    ('int[] faceVertexCounts = [3]', '', 'missing'),
    ('[3]', '[3] int[] faceVertexCounts = [3]', 'duplicate'),
    ('(4,5,6)', '(4,5)', 'expected'),
    ('(4,5,6)', '(4,5,6,7)', 'expected'),
    ('[1,2,0]', '[1,,0]', 'integers'),
    ('[1,2,0]', '[1 2 0]', 'expected'),
])
def test_invalid_data(old, new, reason):
    with pytest.raises(ValueError, match=reason):
        parse_usda_meshes(HEADER + SMALL.replace(old, new))


@pytest.mark.parametrize('value', ['nan', '-inf', '+Infinity', '1e999', '-3.5e38'])
def test_nonfinite_points(value):
    with pytest.raises(ValueError, match='finite'):
        parse_usda_meshes(HEADER + SMALL.replace('(4,5,6)', f'(4,{value},6)'))


@pytest.mark.parametrize('suffix', ['[1,2,', '(10,11', '(10,11,12)', '(10,11,12)]'])
def test_truncated_input(suffix):
    with pytest.raises(ValueError, match='end of input'):
        parse_usda_meshes(HEADER + SMALL[:SMALL.index(suffix) + len(suffix)])


@pytest.mark.parametrize('counts', ['[4]', '[2]', '[3,4]', '[0]', '[-3]'])
def test_only_triangles(counts):
    with pytest.raises(NotImplementedError, match='non-triangle'):
        parse_usda_meshes(HEADER + SMALL.replace('[3]', counts))


@pytest.mark.parametrize(('source', 'reason'), [
    ('def Xform "Parent" (prepend references = @a.usda@) {}', 'references'),
    ('def Xform "Parent" (references = </Panel>) {}', 'references'),
    ('def Xform "Parent" (payload = @a.usdc@) {}', 'payload'),
    ('def Xform "Parent" (instanceable = true) {}', 'instanceable'),
    ('def PointInstancer "Copies" {}', 'PointInstancer'),
    ('def Xform "Parent" { double3 xformOp:translate = (1,2,3) ' + SMALL + '}', 'transform'),
    (SMALL[:-1] + 'uniform token[] xformOpOrder = [] }', 'xformOpOrder'),
    (SMALL.replace('points =', 'points.timeSamples ='), 'timeSamples'),
    ('(subLayers = [@other.usda@])', 'subLayers'),
    ('(startTimeCode = 1)', 'animation'),
])
def test_unsupported_constructs(source, reason):
    with pytest.raises(NotImplementedError, match=reason):
        parse_usda_meshes(HEADER + source)


@pytest.mark.parametrize('source', [b'PXR-USDC\x00', 'PXR-USDC', HEADER + '\x00'])
def test_binary_input(source):
    with pytest.raises(NotImplementedError, match='binary'):
        parse_usda_meshes(source)


def test_duplicate_path():
    with pytest.raises(ValueError, match='duplicate prim'):
        parse_usda_meshes(HEADER + PANEL + SMALL)


def test_empty_arrays_have_three_columns():
    source = '''#usda 1.0 # empty mesh
    def Mesh "Empty" {
        int[] faceVertexCounts = []
        int[] faceVertexIndices = []
        point3f[] points = []
    }'''
    mesh, = parse_usda_meshes(source.replace('\n', '\r'))
    assert mesh.points.shape == mesh.triangles.shape == (0, 3)


def test_requires_usda_header():
    with pytest.raises(ValueError, match='header'):
        parse_usda_meshes(SMALL)
