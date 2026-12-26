"""ns.usd: every reader on a small USDA stage, path and text sources, binary USD refused."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

import neuron_sim.usd as usd
from neuron_sim.errors import InvalidArgumentError, InvalidTypeError, OutOfRangeError, UnsupportedModelError
from neuron_sim.io.usd.usd_cable_materials import parse_usd_cable_materials
from neuron_sim.io.usd.usd_cloth_layout import build_usd_cloth_layout
from neuron_sim.io.usd.usd_cloth_materials import parse_usd_cloth_materials
from neuron_sim.io.usd.usd_step_extension import compile_for, compile_usd, load_usd
from neuron_sim.io.usd_geometry.usd_linear_curves import parse_usda_linear_curves
from neuron_sim.io.usd_geometry.usd_particle_points import parse_usd_particle_points
from neuron_sim.io.usd_geometry.usd_tet_layout import parse_usd_tet_layout
from neuron_sim.io.usd_geometry.usda_mesh import parse_usda_meshes
from neuron_sim.io.usd_physics.usd_limit_provenance import usd_limit_provenance
from neuron_sim.sim import Sim

HEADER = '#usda 1.0\n'

# Rigid: one ball on a vertical slider limited to [.01, .4] m (stage units are centimetres).
APIS = '(prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI"])'
BODY = f'def Sphere "Ball" {APIS} {{ double radius = 25 float physics:mass = 2 }}'
SCENE = '''def PhysicsScene "Physics" {
    vector3f physics:gravityDirection = (0,0,-2)
    float physics:gravityMagnitude = 800
    int physics:timeStepsPerSecond = 128
}'''
SLIDER = '''def PhysicsPrismaticJoint "Slide" { rel physics:body1 = </Ball> token physics:axis = "Z"
    float physics:lowerLimit = 1 float physics:upperLimit = 40 }'''
RIGID = HEADER + '(upAxis="Z")' + SCENE + BODY + SLIDER

# FEM: two tetrahedra sharing a face, the second authored with negative orientation.
TETS = HEADER + '''def TetMesh "Body" {
    custom uniform int[] materialIds = [17, 2,]; // per original row
    int4[] tetVertexIndices = [(0,1,2,3), (0,1,2,4),]
    point3f[] points = [(0,0,0), (2,0,0), (0,3,0), (0,0,1), (0,0,-2)]
}'''

# Particles: centimetre stage, no ids, no velocities.
PARTICLES = HEADER + 'def Points "Dust" { point3f[] points = [(100, -50, 25), (0, 0, 0)] }'

# Plain triangle meshes.
PANEL = HEADER + '''def Mesh "Panel" {
    point3f[] points = [(-1.25,0,2), (0,0,0), (1,0,0), (0,3,0)]
    int[] faceVertexCounts = [3,3]
    int[] faceVertexIndices = [2,0,1, 2,3,0]
}'''
SHEET = HEADER + '''def Mesh "Sheet" {
    point3f[] points = [(0,0,0), (2,0,0), (0,1,0), (2,1,0)]
    int[] faceVertexCounts = [3,3]
    int[] faceVertexIndices = [0,1,2, 2,1,3]
}'''

# Cloth: three faces with two material regions and a UV seam.
CLOTH = HEADER + '''def Mesh "Panel" {
    point3f[] points = [(0,0,0), (2,0,0), (1,1,0), (0,0,-1), (2,1,0)]
    int[] faceVertexCounts = [3,3,3]
    int[] faceVertexIndices = [0,1,2, 1,0,3, 2,1,4]
    custom texCoord2f[] cloth:uv = [(5,5),(4,5),(5,6), (0,0),(0,1),(1,1), (0,0),(1,0),(.5,1)]
    custom int[] cloth:referenceFaces = [2,0,1];
    custom int[] cloth:region = [1,0,0]
    custom float2[] cloth:warpAxis = [(0,2),(3,0)]
    custom float2[] cloth:weftAxis = [(3,0),(0,4)]
    custom float[] cloth:warp = [2,8]
    custom float[] cloth:weft = [6,4]
    custom float[] cloth:shear = [0,3]
    custom float[] cloth:stiffness = [5,16]
    custom float[] cloth:damping = [1,.25]
}'''

# Cable geometry: two open curves, coincident ends kept as distinct nodes.
CURVES = HEADER + '''def BasisCurves "Wire" {
    uniform token type = "linear"
    int[] curveVertexCounts = [3, 4]
    point3f[] points = [(0,0,0), (3,0,0), (3,4,0), # coincident ends, distinct nodes
                        (3,4,0), (3,4,-12), (3,9,-12), (3,9,0),]
    float[] widths = [2,4,6,8,10,12,14]
}'''

# Cable materials: one bent chain with a principal axis and stiffness.
CABLE = HEADER + '''def BasisCurves "Cable" {
    uniform token type = "linear"
    uniform token wrap = "nonperiodic"
    point3f[] points = [(0,0,0), (1,0,0), (1,1,0)]
    int[] curveVertexCounts = [3]
    custom vector3f cable:principalAxis = (0,1,0)
    custom float2 cable:bendingStiffness = (2,8)
    custom float cable:torsionStiffness = 4
}'''

# (public reader, stage, reader under neuron_sim.io it must equal)
READERS = {
    'tet_meshes': (usd.tet_meshes, TETS, parse_usd_tet_layout),
    'particles': (usd.particles, PARTICLES, parse_usd_particle_points),
    'meshes': (usd.meshes, PANEL, parse_usda_meshes),
    'cloth_materials': (usd.cloth_materials, CLOTH, parse_usd_cloth_materials),
    'curves': (usd.curves, CURVES, parse_usda_linear_curves),
    'cable_materials': (usd.cable_materials, CABLE, parse_usd_cable_materials),
    'cloth_layout': (usd.cloth_layout, CLOTH,
                     lambda text: build_usd_cloth_layout(parse_usd_cloth_materials(text)[0].mesh,
                                                         parse_usd_cloth_materials(text)[0].reference, ())),
}
ALL = {**{name: reader for name, (reader, _, _) in READERS.items()}, 'compile': usd.compile, 'load': usd.load}
EVERY_READER = pytest.mark.parametrize('reader', list(ALL.values()), ids=list(ALL))
MODEL_FIELDS = ('body_parentid', 'body_pos', 'body_quat', 'body_mass', 'body_inertia', 'body_ipos', 'jnt_type',
                'jnt_limited', 'jnt_axis', 'jnt_pos', 'jnt_range', 'geom_type', 'geom_size', 'geom_bodyid')


def _same(actual, expected, where='result'):
    """Exact equality of reader results: dataclasses field by field, arrays with dtype, mappings by key."""
    assert type(actual) is type(expected), where
    if dataclasses.is_dataclass(expected):
        for field in dataclasses.fields(expected):
            _same(getattr(actual, field.name), getattr(expected, field.name), f'{where}.{field.name}')
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected, err_msg=where, strict=True)
    elif isinstance(expected, dict):
        assert list(actual) == list(expected), where
        for key in expected:
            _same(actual[key], expected[key], f'{where}[{key!r}]')
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), where
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            _same(left, right, f'{where}[{index}]')
    else:
        assert actual == expected, where


def _same_model(actual, expected):
    assert (actual.nq, actual.nv, actual.nbody, actual.njnt, actual.ngeom) == (
        expected.nq, expected.nv, expected.nbody, expected.njnt, expected.ngeom)
    for name in MODEL_FIELDS:
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), err_msg=name)
    assert actual.opt.timestep == expected.opt.timestep
    np.testing.assert_array_equal(actual.opt.gravity, expected.opt.gravity)


def _write(tmp_path, text, name='stage.usda'):
    path = tmp_path / name
    path.write_text(text, encoding='utf-8')
    return path


# ------------------------------------------------------------------------------------------- readers


@pytest.mark.parametrize('name', list(READERS))
def test_reader_equals_io_reader(name):
    reader, text, reference = READERS[name]
    _same(reader(text), reference(text))


@pytest.mark.parametrize('name', list(READERS))
def test_path_and_text_give_the_same_result(name, tmp_path):
    reader, text, _ = READERS[name]
    path = _write(tmp_path, text)
    expected = reader(text)
    _same(reader(path), expected)
    _same(reader(str(path)), expected)
    _same(reader(_write(tmp_path, text, 'UPPER.USDA')), expected)


def test_leading_whitespace_before_header_is_text():
    _same(usd.meshes('\n    ' + PANEL), usd.meshes(PANEL))


def test_tet_meshes_feed_fem():
    layout = usd.tet_meshes(TETS)
    assert layout.points.dtype == np.float32
    assert layout.tets.dtype == layout.material_ids.dtype == np.int32
    np.testing.assert_array_equal(layout.points, [[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1], [0, 0, -2]])
    np.testing.assert_array_equal(layout.tets, [[0, 1, 2, 3], [0, 2, 1, 4]])
    np.testing.assert_array_equal(layout.material_ids, [17, 2])
    assert layout.tet_sources == (('/Body', 0), ('/Body', 1))
    assert layout.faces.shape == (6, 3)


def test_particles_feed_sph_and_mpm():
    record, = usd.particles(PARTICLES)
    assert record.path == '/Dust'
    np.testing.assert_array_equal(record.ids, [0, 1])
    np.testing.assert_array_equal(record.position, [[1, -.5, .25], [0, 0, 0]])
    np.testing.assert_array_equal(record.velocity, np.zeros((2, 3), np.float32), strict=True)
    assert record.widths is None


def test_meshes():
    mesh, = usd.meshes(PANEL)
    assert (mesh.name, mesh.path) == ('Panel', '/Panel')
    np.testing.assert_array_equal(mesh.points, [[-1.25, 0, 2], [0, 0, 0], [1, 0, 0], [0, 3, 0]])
    np.testing.assert_array_equal(mesh.triangles, [[2, 0, 1], [2, 3, 0]])


def test_cloth_materials():
    table, = usd.cloth_materials(CLOTH)
    assert table.mesh.path == '/Panel'
    np.testing.assert_array_equal(table.mesh.triangles, [[0, 1, 2], [1, 0, 3], [2, 1, 4]])
    np.testing.assert_array_equal(table.reference_faces, [2, 0, 1])
    np.testing.assert_allclose(table.reference, [[[0, 0], [1, 0], [.5, 1]], [[0, 0], [0, -1], [1, 0]],
                                                 [[0, 0], [1, 0], [1, 1]]], rtol=0, atol=1e-6)
    assert table.hinges.shape == (0, 4)


def test_cloth_layout_defaults_to_the_cloth_material():
    table, = usd.cloth_materials(CLOTH)
    layout = usd.cloth_layout(CLOTH, fixed_nodes=[3])
    _same(layout, build_usd_cloth_layout(table.mesh, table.reference, [3]))
    np.testing.assert_array_equal(layout.fixed_nodes, [3])
    np.testing.assert_array_equal(layout.material, table.reference)


def test_cloth_layout_bad_fixed_node_is_invalid_argument():
    with pytest.raises(InvalidArgumentError, match='fixed node'):
        usd.cloth_layout(CLOTH, fixed_nodes=[999])


def test_cloth_layout_with_explicit_material():
    mesh, = usd.meshes(SHEET)
    material = mesh.points[:, :2]
    layout = usd.cloth_layout(SHEET, material=material, fixed_nodes=[0])
    _same(layout, build_usd_cloth_layout(mesh, material, [0]))
    np.testing.assert_array_equal(layout.hinges, [[1, 2, 0, 3]])
    np.testing.assert_array_equal(layout.boundary_edges, [[0, 1], [2, 0], [1, 3], [3, 2]])
    np.testing.assert_array_equal(layout.fixed_nodes, [0])


def test_cloth_layout_needs_a_material():
    with pytest.raises(InvalidArgumentError, match='material='):
        usd.cloth_layout(SHEET)


def test_curves_feed_cable_geometry():
    graph, = usd.curves(CURVES)
    assert (graph.name, graph.path, graph.wrap) == ('Wire', '/Wire', 'nonperiodic')
    np.testing.assert_array_equal(graph.edges, [[0, 1], [1, 2], [3, 4], [4, 5], [5, 6]])
    np.testing.assert_array_equal(graph.edge_length, [3, 4, 12, 5, 12])
    np.testing.assert_array_equal(graph.radius, [1, 2, 3, 4, 5, 6, 7])


def test_cable_materials():
    table, = usd.cable_materials(CABLE)
    assert table.path == '/Cable'
    assert table.position.shape == (3, 3)
    assert table.edges.shape == (2, 2)
    assert table.frame.shape[0] == table.stiffness.shape[0] == len(table.position)


# --------------------------------------------------------------------------------------------- rigid


def test_compile_equals_compile_usd(tmp_path):
    _same_model(usd.compile(RIGID), compile_usd(RIGID))
    path = _write(tmp_path, RIGID)
    _same_model(usd.compile(path), compile_usd(path))
    _same_model(usd.compile(str(path)), compile_usd(RIGID))


def test_compile_keeps_infinite_limits():
    one_sided = RIGID.replace('float physics:upperLimit = 40', '')
    model = usd.compile(one_sided)
    assert np.isposinf(model.jnt_range[0, 1])


def test_compile_reads_sublayers_next_to_the_file(tmp_path):
    _write(tmp_path, HEADER + BODY, 'base.usda')
    root = _write(tmp_path, HEADER + '(subLayers=[@base.usda@] upAxis="Z")\n' + SCENE + SLIDER, 'root.usda')
    model = usd.compile(root)
    _same_model(model, compile_usd(Path(root)))
    assert (model.nbody, model.njnt) == (2, 1)
    with pytest.raises(NotImplementedError):
        usd.compile(root.read_text())


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_load_equals_load_usd(dtype, tmp_path):
    sim = usd.load(RIGID, nenv=2, dtype=dtype)
    assert isinstance(sim, Sim)
    assert (sim.nenv, sim.device, sim.dtype) == (2, 'cpu', np.dtype(dtype))
    np.testing.assert_array_equal(sim._model.jnt_range, compile_for(RIGID, dtype).jnt_range)
    reference = load_usd(RIGID, nenv=2, dtype=dtype)
    for key, value in reference.read('qpos', 'qvel', 'time').items():
        np.testing.assert_array_equal(sim.read(key)[key], value, strict=True)
    from_path = usd.load(_write(tmp_path, RIGID), nenv=2, dtype=dtype)
    np.testing.assert_array_equal(from_path._model.jnt_range, sim._model.jnt_range)


@pytest.mark.parametrize('device', ['cpu', 'CPU', 'reference', 'Reference'])
def test_load_device_names(device):
    assert usd.load(RIGID, device=device).device == 'cpu'


def test_limit_sources():
    sim = usd.load(RIGID, nenv=2)
    sim.write(qpos=np.array([[0.], [.5]], np.float32))
    sim.step()
    lower, upper = usd.limit_sources(sim), usd.limit_sources(sim, env=1)
    assert set(lower.row_for) == {('/Slide:transZ', 'lower')}
    assert set(upper.row_for) == {('/Slide:transZ', 'upper')}
    assert upper.by_row == usd_limit_provenance(sim._model, sim._data, env=1).by_row
    assert [joint.name for joint in lower.by_path['/Slide']] == ['/Slide:transZ']


def test_limit_sources_with_every_body_fixed_is_empty():
    sim = usd.load(HEADER + '(upAxis="Z")' + SCENE + BODY + 'def PhysicsFixedJoint "Fix" {rel physics:body1=</Ball>}')
    assert sim._model.nv == 0
    sources = usd.limit_sources(sim)
    assert dict(sources.by_row) == {} and dict(sources.row_for) == {}


def test_limit_sources_refuses_bad_rows():
    sim = usd.load(RIGID, nenv=2)
    for env in (2, -1):
        with pytest.raises(OutOfRangeError):
            usd.limit_sources(sim, env=env)
    for env in (1.0, True, '0'):
        with pytest.raises(InvalidTypeError):
            usd.limit_sources(sim, env=env)


# ------------------------------------------------------------------------------------------ refusals


@EVERY_READER
@pytest.mark.parametrize('suffix', ['.usd', '.usdc', '.usdz', '.USDZ'])
def test_binary_suffixes_refused(reader, suffix, tmp_path):
    for source in (tmp_path / f'stage{suffix}', str(tmp_path / f'stage{suffix}')):
        with pytest.raises(UnsupportedModelError, match='export the stage as .usda text'):
            reader(source)


@EVERY_READER
def test_binary_content_refused(reader, tmp_path):
    path = tmp_path / 'stage.usda'
    path.write_bytes(b'PXR-USDC' + bytes(32))
    with pytest.raises(UnsupportedModelError, match='binary USD is not supported'):
        reader(path)


# A malformed stage (the prim /Ball twice) and a stage with a feature that is not read (a sublayer of text).
MALFORMED = RIGID + BODY
UNREAD = HEADER + '(subLayers=[@base.usda@] upAxis="Z")\n' + SCENE + SLIDER
RIGID_ENTRIES = {'compile': usd.compile, 'load': usd.load, 'Sim': Sim}


@pytest.mark.parametrize('entry', list(RIGID_ENTRIES.values()), ids=list(RIGID_ENTRIES))
def test_every_rigid_entry_raises_the_same_class_for_the_same_stage(entry):
    with pytest.raises(InvalidArgumentError, match='duplicate prim') as info:
        entry(MALFORMED)
    assert isinstance(info.value, ValueError) and isinstance(info.value.__cause__, ValueError)
    with pytest.raises(UnsupportedModelError) as info:
        entry(UNREAD)
    assert isinstance(info.value, NotImplementedError)
    assert type(info.value.__cause__) is NotImplementedError


TIME_SAMPLED = RIGID.replace('double radius = 25',
                             'double3 xformOp:translate.timeSamples = {0: (0,0,0)} double radius = 25')


@pytest.mark.parametrize('entry', list(RIGID_ENTRIES.values()), ids=list(RIGID_ENTRIES))
def test_every_rigid_entry_refuses_a_time_sampled_translate(entry):
    with pytest.raises(UnsupportedModelError, match='timeSamples') as info:
        entry(TIME_SAMPLED)
    assert isinstance(info.value, NotImplementedError)
    assert type(info.value.__cause__) is NotImplementedError


def test_load_dtype_follows_sim():
    assert usd.load(RIGID, dtype=None).dtype == Sim(RIGID, dtype=None).dtype == np.float32
    for dtype in ('not-a-dtype', np.int32, np.float16):
        with pytest.raises(InvalidTypeError):
            usd.load(RIGID, dtype=dtype)


def test_unsupported_model_error_is_not_implemented():
    with pytest.raises(NotImplementedError):
        usd.meshes('stage.usdz')


@EVERY_READER
@pytest.mark.parametrize('source', [42, None, b'#usda 1.0\n', '', 'stage.txt', 'def Mesh "Panel" {}',
                                    Path('stage.json')],
                         ids=['int', 'none', 'bytes', 'empty', 'txt', 'headerless', 'json'])
def test_other_sources_refused(reader, source):
    with pytest.raises(InvalidArgumentError):
        reader(source)


@EVERY_READER
def test_missing_file(reader, tmp_path):
    with pytest.raises(FileNotFoundError):
        reader(tmp_path / 'missing.usda')


def test_public_names():
    assert usd.__all__ == ['compile', 'load', 'tet_meshes', 'particles', 'meshes', 'cloth_materials',
                           'cloth_layout', 'curves', 'cable_materials', 'limit_sources']
    for name in usd.__all__:
        assert getattr(usd, name).__doc__
