"""Reading surface and tetrahedral mesh files: OBJ, STL, Gmsh, VTK and TetGen, written small to tmp_path."""

import sys

import numpy as np
import pytest

from neuron_sim.deformables import mesh_files
from neuron_sim.errors import DependencyError, SceneError

NODES = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]
TETS = [[0, 1, 2, 3], [1, 2, 3, 4]]

SQUARE = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]


@pytest.fixture
def no_trimesh(monkeypatch):
    """Make ``import trimesh`` fail, whether or not the package is installed."""
    monkeypatch.setitem(sys.modules, 'trimesh', None)


def _check(nodes, tets, expected_nodes=NODES, expected_tets=TETS):
    assert nodes.dtype == np.float64 and tets.dtype == np.int64
    np.testing.assert_array_equal(nodes, expected_nodes)
    np.testing.assert_array_equal(tets, expected_tets)


# ---------------------------------------------------------------- surfaces


OBJ = """# a square split in a fan, then a triangle with a negative index
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vt 0 0
vn 0 0 1
f 1/1/1 2/1/1 3/1/1 4/1/1
v 0 0 1
f -1 1 2
"""


def test_read_obj(tmp_path):
    path = tmp_path / 'part.obj'
    path.write_text(OBJ)
    vertices, faces = mesh_files.read_obj(path)
    assert vertices.dtype == np.float64 and faces.dtype == np.int64
    np.testing.assert_array_equal(vertices, SQUARE + [[0.0, 0.0, 1.0]])
    np.testing.assert_array_equal(faces, [[0, 1, 2], [0, 2, 3], [4, 0, 1]])


def test_read_obj_names_the_file_and_line_of_an_error(tmp_path):
    path = tmp_path / 'bad.obj'
    path.write_text('v 0 0 0\nv 1 x 0\n')
    with pytest.raises(SceneError, match='line 2') as caught:
        mesh_files.read_obj(path)
    assert str(path) in str(caught.value)


def test_read_obj_refuses_an_index_out_of_range(tmp_path):
    path = tmp_path / 'bad.obj'
    path.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\nf 1 2 7\n')
    with pytest.raises(SceneError, match='line 5'):
        mesh_files.read_obj(path)


STL_ASCII = """solid two
facet normal 0 0 1
 outer loop
  vertex 0 0 0
  vertex 1 0 0
  vertex 1 1 0
 endloop
endfacet
facet normal 0 0 1
 outer loop
  vertex 0 0 0
  vertex 1 1 0
  vertex 0 1 0
 endloop
endfacet
endsolid two
"""


def test_read_ascii_stl_welds_corners(tmp_path):
    path = tmp_path / 'square.stl'
    path.write_text(STL_ASCII)
    vertices, faces = mesh_files.read_stl(path)
    np.testing.assert_array_equal(vertices, SQUARE)
    np.testing.assert_array_equal(faces, [[0, 1, 2], [0, 2, 3]])


def test_read_binary_stl_welds_corners(tmp_path):
    records = np.zeros(2, dtype=[('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
    records['normal'] = [0.0, 0.0, 1.0]
    records['vertices'][0] = [SQUARE[0], SQUARE[1], SQUARE[2]]
    records['vertices'][1] = [SQUARE[0], SQUARE[2], SQUARE[3]]
    header = b'solid but binary'.ljust(80, b' ')          # a binary header may start with "solid"
    path = tmp_path / 'square.stl'
    path.write_bytes(header + np.uint32(2).tobytes() + records.tobytes())
    vertices, faces = mesh_files.read_stl(path)
    assert vertices.dtype == np.float64
    np.testing.assert_array_equal(vertices, SQUARE)
    np.testing.assert_array_equal(faces, [[0, 1, 2], [0, 2, 3]])


def test_read_stl_refuses_a_facet_that_is_not_a_triangle(tmp_path):
    path = tmp_path / 'bad.stl'
    path.write_text('solid bad\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nendloop\nendfacet\n'
                    'endsolid bad\n')
    with pytest.raises(SceneError, match='line 2'):
        mesh_files.read_stl(path)


@pytest.mark.parametrize('text, match', [
    ('solid cut\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\n', 'ends inside a facet'),
    ('solid loose\nvertex 0 0 0\nvertex 1 0 0\nendsolid loose\n', 'line 2.*outside a facet'),
    ('solid open\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\n'
     'facet normal 0 0 1\n', 'line 2.*not closed'),
], ids=['cut-off', 'vertex-outside', 'unclosed'])
def test_read_stl_refuses_a_broken_ascii_file(tmp_path, text, match):
    path = tmp_path / 'broken.stl'
    path.write_text(text)
    with pytest.raises(SceneError, match=match):
        mesh_files.read_stl(path)


def test_load_surface_without_trimesh_reads_obj_and_scales(tmp_path, no_trimesh):
    path = tmp_path / 'part.obj'
    path.write_text(OBJ)
    vertices, faces = mesh_files.load_surface(path, scale=(2.0, 3.0, 4.0))
    np.testing.assert_array_equal(vertices[2], [2.0, 3.0, 0.0])
    np.testing.assert_array_equal(faces[0], [0, 1, 2])


def test_load_surface_rewinds_faces_when_the_scale_mirrors(tmp_path, no_trimesh):
    path = tmp_path / 'square.stl'
    path.write_text(STL_ASCII)
    vertices, faces = mesh_files.load_surface(path, scale=(-1.0, 1.0, 1.0))
    np.testing.assert_array_equal(vertices[1], [-1.0, 0.0, 0.0])
    np.testing.assert_array_equal(faces, [[0, 2, 1], [0, 3, 2]])


def test_ply_without_trimesh_is_refused(tmp_path, no_trimesh):
    path = tmp_path / 'part.ply'
    path.write_text('ply\nformat ascii 1.0\nelement vertex 0\nend_header\n')
    with pytest.raises(DependencyError, match='pip install trimesh'):
        mesh_files.load_surface(path)


@pytest.mark.parametrize('name', ['beam.msh', 'beam.vtk', 'beam.node', 'beam.ele'])
def test_load_surface_points_a_tet_file_to_file(tmp_path, no_trimesh, name):
    path = tmp_path / name
    path.write_text('tetrahedra\n')
    with pytest.raises(SceneError, match='tetrahedral mesh file.*file='):
        mesh_files.load_surface(path)


def test_load_surface_refuses_a_missing_file(tmp_path):
    with pytest.raises(SceneError, match='no such file'):
        mesh_files.load_surface(tmp_path / 'missing.obj')


@pytest.mark.parametrize('scale', [0.0, float('nan'), (1.0, 2.0)])
def test_load_surface_refuses_a_bad_scale(tmp_path, scale):
    path = tmp_path / 'part.obj'
    path.write_text(OBJ)
    with pytest.raises(SceneError, match='scale'):
        mesh_files.load_surface(path, scale=scale)


def test_weld_vertices_keeps_first_occurrence_order():
    vertices = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-0.0, 0.0, 0.0]]
    welded, faces = mesh_files.weld_vertices(vertices, [[0, 1, 2], [3, 2, 1]])
    np.testing.assert_array_equal(welded, [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    np.testing.assert_array_equal(faces, [[0, 1, 0], [1, 0, 1]])


# ---------------------------------------------------------------- tetrahedra


MSH22 = """$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
1
3 1 "body"
$EndPhysicalNames
$Nodes
5
10 0 0 0
20 1 0 0
30 0 1 0
40 0 0 1
50 1 1 1
$EndNodes
$Elements
3
1 1 2 0 1 10 20
2 4 2 1 1 10 20 30 40
3 4 2 1 1 20 30 40 50
$EndElements
"""

MSH41 = """$MeshFormat
4.1 0 8
$EndMeshFormat
$Entities
0 0 0 1
1 0 0 0 1 1 1 0 0
$EndEntities
$Nodes
2 5 1 5
3 1 0 3
1
2
3
0 0 0
1 0 0
0 1 0
3 1 0 2
4
5
0 0 1
1 1 1
$EndNodes
$Elements
2 3 1 3
2 1 2 1
1 1 2 3
3 1 4 2
2 1 2 3 4
3 2 3 4 5
$EndElements
"""


def test_read_msh_22(tmp_path):
    path = tmp_path / 'two.msh'
    path.write_text(MSH22)
    _check(*mesh_files.read_msh(path))


def test_read_msh_41(tmp_path):
    path = tmp_path / 'two.msh'
    path.write_text(MSH41)
    _check(*mesh_files.read_msh(path))


def test_read_msh_refuses_an_unknown_node(tmp_path):
    path = tmp_path / 'bad.msh'
    path.write_text(MSH22.replace('3 4 2 1 1 20 30 40 50', '3 4 2 1 1 20 30 40 60'))
    with pytest.raises(SceneError, match='line 20') as caught:
        mesh_files.read_msh(path)
    assert 'bad.msh' in str(caught.value)


def test_read_msh_refuses_binary_files(tmp_path):
    path = tmp_path / 'binary.msh'
    path.write_text(MSH22.replace('2.2 0 8', '2.2 1 8'))
    with pytest.raises(SceneError, match='ASCII'):
        mesh_files.read_msh(path)


def test_read_msh_refuses_a_file_without_tetrahedra(tmp_path):
    path = tmp_path / 'lines.msh'
    path.write_text(MSH22.replace('2 4 2 1 1 10 20 30 40', '2 1 2 1 1 10 20')
                    .replace('3 4 2 1 1 20 30 40 50', '3 1 2 1 1 20 30'))
    with pytest.raises(SceneError, match='element type 4'):
        mesh_files.read_msh(path)


VTK_LEGACY = """# vtk DataFile Version 3.0
two tetrahedra
ASCII
DATASET UNSTRUCTURED_GRID
POINTS 5 double
0 0 0 1 0 0 0 1 0
0 0 1 1 1 1
CELLS 3 14
3 0 1 2
4 0 1 2 3
4 1 2 3 4
CELL_TYPES 3
5
10
10
CELL_DATA 3
SCALARS id int 1
LOOKUP_TABLE default
0 1 2
"""

VTK_51 = """# vtk DataFile Version 5.1
two tetrahedra
ASCII
DATASET UNSTRUCTURED_GRID
POINTS 5 float
0 0 0 1 0 0 0 1 0 0 0 1 1 1 1
METADATA
INFORMATION 0

CELLS 3 8
OFFSETS vtktypeint64
0 4 8
CONNECTIVITY vtktypeint64
0 1 2 3 1 2 3 4
CELL_TYPES 2
10
10
"""


@pytest.mark.parametrize('text', [VTK_LEGACY, VTK_51], ids=['classic', 'offsets'])
def test_read_vtk(tmp_path, text):
    path = tmp_path / 'two.vtk'
    path.write_text(text)
    _check(*mesh_files.read_vtk(path))


def test_read_vtk_refuses_binary_files(tmp_path):
    path = tmp_path / 'binary.vtk'
    path.write_text(VTK_LEGACY.replace('ASCII', 'BINARY'))
    with pytest.raises(SceneError, match='line 3'):
        mesh_files.read_vtk(path)


def test_read_vtk_names_the_line_of_a_bad_number(tmp_path):
    path = tmp_path / 'bad.vtk'
    path.write_text(VTK_LEGACY.replace('0 0 1 1 1 1', '0 0 1 1 one 1'))
    with pytest.raises(SceneError, match='line 7'):
        mesh_files.read_vtk(path)


@pytest.mark.parametrize('old, new, line', [
    ('POINTS 5 double', 'POINTS -1 double', 'line 5'),
    ('POINTS 5 double', 'POINTS -2 double', 'line 5'),
    ('CELLS 3 14', 'CELLS 3 -14', 'line 8'),
    ('CELL_TYPES 3', 'CELL_TYPES -3', 'line 12'),
], ids=['points-1', 'points-2', 'cells', 'cell-types'])
def test_read_vtk_refuses_a_negative_count(tmp_path, old, new, line):
    path = tmp_path / 'negative.vtk'
    path.write_text(VTK_LEGACY.replace(old, new))
    with pytest.raises(SceneError, match=f'{line}: negative count'):
        mesh_files.read_vtk(path)


NODE_1 = """# five nodes, numbered from 1
5 3 0 0
1 0 0 0
2 1 0 0
3 0 1 0
4 0 0 1
5 1 1 1
"""

ELE_1 = """2 4 1
1 1 2 3 4 1.0
2 2 3 4 5 1.0
"""


@pytest.mark.parametrize('first', [0, 1])
@pytest.mark.parametrize('given', ['.node', '.ele'])
def test_read_tetgen(tmp_path, first, given):
    shift = 1 - first
    node = '\n'.join([NODE_1.splitlines()[1]] + [
        ' '.join([str(int(line.split()[0]) - shift)] + line.split()[1:]) for line in NODE_1.splitlines()[2:]])
    ele = '\n'.join([ELE_1.splitlines()[0]] + [
        ' '.join([line.split()[0]] + [str(int(item) - shift) for item in line.split()[1:5]] + line.split()[5:])
        for line in ELE_1.splitlines()[1:]])
    (tmp_path / 'two.node').write_text(node + '\n')
    (tmp_path / 'two.ele').write_text(ele + '\n')
    _check(*mesh_files.read_tetgen(tmp_path / f'two{given}'))


def test_read_tetgen_needs_both_files(tmp_path):
    (tmp_path / 'one.node').write_text(NODE_1)
    with pytest.raises(SceneError, match='one.ele'):
        mesh_files.read_tetgen(tmp_path / 'one.node')


@pytest.mark.parametrize('name, text', [('two.msh', MSH41), ('two.vtk', VTK_LEGACY), ('two.node', NODE_1)])
def test_load_tets_picks_the_reader_from_the_suffix(tmp_path, name, text):
    (tmp_path / name).write_text(text)
    if name.endswith('.node'):
        (tmp_path / 'two.ele').write_text(ELE_1)
    _check(*mesh_files.load_tets(tmp_path / name))


def test_load_tets_refuses_an_unknown_suffix(tmp_path):
    path = tmp_path / 'two.inp'
    path.write_text('')
    with pytest.raises(SceneError, match='.msh'):
        mesh_files.load_tets(path)


def test_suffix_tables():
    assert '.obj' in mesh_files.SURFACE_SUFFIXES and '.stl' in mesh_files.SURFACE_SUFFIXES
    assert set(mesh_files.TET_SUFFIXES) == {'.msh', '.vtk', '.node', '.ele'}
