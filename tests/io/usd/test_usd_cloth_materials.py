"""Analytic checks on a three-panel USDA patch with two ordered hinges."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.io.usd.usd_cloth_materials import parse_usd_cloth_materials
from neuron_sim.cloth.core.cloth_crease_history.reference import cloth_crease_history
from neuron_sim.cloth.core.cloth_orthotropic.reference import cloth_orthotropic
from neuron_sim.cloth.core.cloth_plastic_metric.reference import cloth_plastic_metric

_GEOMETRY = '''
    point3f[] points = [(0,0,0), (2,0,0), (1,1,0), (0,0,-1), (2,1,0)]
    int[] faceVertexCounts = [3,3,3]
    int[] faceVertexIndices = [0,1,2, 1,0,3, 2,1,4]
'''
_MATERIAL = '''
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
'''
_PLASTIC = '''
    custom bool[] cloth:enabled = [false,true]
    custom float[] cloth:warpYield = [.25,.125]
    custom float[] cloth:weftYield = [.5,0]
'''
_HINGES = 'custom int4[] cloth:hinges = [(2,1,4,0),(0,1,2,3)]\n'
_CREASE = '''
    custom int2[] cloth:creaseEdges = [(0,1)]
    custom float[] cloth:restAngle = [.25]
    custom float[] cloth:yieldMin = [-.125]
    custom float[] cloth:yieldMax = [.5]
'''
_PATCH = _GEOMETRY + _MATERIAL + _PLASTIC + _HINGES + _CREASE


def _load(body=_PATCH):
    table, = parse_usd_cloth_materials('#usda 1.0\ndef Mesh "Panel" {\n' + body + '\n}')
    return table


def _close(actual, expected, term_sum=None):
    assert actual.dtype == np.float32
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    scale = np.abs(expected) if term_sum is None else np.asarray(term_sum)
    ratio = np.abs(actual.astype(np.float64) - expected) / ((scale + 1) * 16 * np.finfo(np.float32).eps)
    assert np.all(ratio <= 1), f'max error / bound: {ratio.max()}'


def test_reference_mapping_keeps_seam_and_winding():
    table = _load()
    assert table.mesh.triangles.dtype == table.reference_faces.dtype == np.int32
    assert_array_equal(table.mesh.triangles, [[0, 1, 2], [1, 0, 3], [2, 1, 4]])
    assert_array_equal(table.reference_faces, [2, 0, 1])
    _close(table.uv, [[[5, 5], [4, 5], [5, 6]], [[0, 0], [0, 1], [1, 1]], [[0, 0], [1, 0], [.5, 1]]])
    _close(table.reference, [[[0, 0], [1, 0], [.5, 1]], [[0, 0], [0, -1], [1, 0]], [[0, 0], [1, 0], [1, 1]]])


def test_oblique_material_basis_is_inverted_not_transposed():
    table = _load(_PATCH.replace('(0,4)', '(3,4)'))
    _close(table.reference[0], [[0, 0], [1, 0], [-.25, 1.25]])
    result = cloth_orthotropic(table.reference, table.mesh.points[None], table.mesh.triangles,
                               table.warp, table.weft, table.shear)
    _close(result.shear_energy[:, 0], [.5 * .625 * 3 * 2.4**2])


def test_region_gather_and_first_face_owns_shared_edge():
    table = _load()
    assert table.region.dtype == table.hinges.dtype == table.hinge_faces.dtype == np.int32
    assert_array_equal(table.region, [1, 0, 0])
    _close(table.warp, [8, 2, 2])
    _close(table.weft, [4, 6, 6])
    _close(table.shear, [3, 0, 0])
    assert_array_equal(table.hinges, [[2, 1, 4, 0], [0, 1, 2, 3]])
    assert_array_equal(table.hinge_faces, [[2, 0], [0, 1]])
    _close(table.stiffness, [5, 16])
    _close(table.damping, [1, .25])


@pytest.mark.parametrize('swapped,warp_energy,weft_energy', [(False, 4.5, 0), (True, 0, 2.25)])
def test_skew_patch_stretched_twice_along_x(swapped, warp_energy, weft_energy):
    body = _PATCH
    if swapped:
        body = body.replace('[(0,2),(3,0)]', '[(0,2),(0,1)]').replace('(0,4)', '(1,0)')
    table = _load(body)
    result = cloth_orthotropic(table.reference, table.mesh.points[None], table.mesh.triangles,
                               table.warp, table.weft, table.shear)
    assert_array_equal(result.valid, [[True, True, True]])
    _close(result.warp_energy[:, 0], [warp_energy])
    _close(result.weft_energy[:, 0], [weft_energy])
    _close(result.shear_energy[:, 0], [0])


def test_plastic_limit_and_disabled_region():
    table = _load()
    assert table.enabled.dtype == np.bool_
    assert_array_equal(table.enabled, [True, False, False])
    _close(table.warp_yield, [.125, .25, .25])
    _close(table.weft_yield, [0, .5, .5])
    result = cloth_plastic_metric(table.reference, table.mesh.points[None], table.mesh.triangles,
                                  table.warp, table.weft, table.shear, table.warp_yield, table.weft_yield,
                                  enabled=table.enabled)
    _close(result.plastic_stretch, [[[2 / np.sqrt(1.25), 1], [1, 1], [1, 1]]])


@pytest.mark.parametrize('edge,rest,lower,upper', [('(0,1)', .25, -.125, .5), ('(1,0)', -.25, -.5, .125)])
def test_directed_edge_at_right_angle(edge, rest, lower, upper):
    table = _load(_PATCH.replace('creaseEdges = [(0,1)]', f'creaseEdges = [{edge}]'))
    assert table.active.dtype == np.bool_
    assert_array_equal(table.active, [False, True])
    _close(table.rest_angle, [0, rest])
    _close(table.yield_min, [0, lower])
    _close(table.yield_max, [0, upper])
    position = np.broadcast_to(table.mesh.points, (7, 5, 3))
    result = cloth_crease_history(position, np.zeros_like(position), table.hinges, table.rest_angle,
                                  table.yield_min, table.yield_max, table.stiffness, table.damping, active=table.active)
    assert_array_equal(result.valid, [[False, True]] * 7)
    _close(result.angle, [[0, np.pi / 2]] * 7)
    _close(result.rest_angle, [[0, np.pi / 2 - upper]] * 7)
    _close(result.plastic_increment, [[0, np.pi / 2 - rest - upper]] * 7,
           [[0, np.pi / 2 + abs(rest) + upper]] * 7)
    _close(result.energy, [[0, 8 * upper**2]] * 7)


def test_all_crease_slots_in_different_order():
    body = _CREASE.replace('[(0,1)]', '[(0,1),(1,2)]').replace('[.25]', '[.25,.75]')
    body = body.replace('[-.125]', '[-.125,-.25]').replace('[.5]', '[.5,1]')
    table = _load(_PATCH.replace(_CREASE, body))
    assert_array_equal(table.active, [True, True])
    _close(table.rest_angle, [-.75, .25])
    _close(table.yield_min, [-1, -.125])
    _close(table.yield_max, [.25, .5])


def test_reversed_hinge_swaps_owner_not_face_rows():
    table = _load(_PATCH.replace('(0,1,2,3)', '(1,0,3,2)'))
    assert_array_equal(table.hinge_faces, [[2, 0], [1, 0]])
    _close(table.stiffness, [5, 5])
    _close(table.rest_angle, [0, -.25])
    _close(table.warp, [8, 2, 2])


def test_optional_groups_and_identity_mapping():
    table = _load(_GEOMETRY + _MATERIAL.replace('custom int[] cloth:referenceFaces = [2,0,1];', ''))
    assert_array_equal(table.reference_faces, [0, 1, 2])
    assert_array_equal(table.enabled, [False] * 3)
    _close(table.warp_yield, [0, 0, 0])
    assert table.hinges.shape == (0, 4)
    assert table.hinge_faces.shape == (0, 2)
    assert table.active.shape == table.rest_angle.shape == (0,)


def test_nested_mesh_paths_do_not_share_tables():
    text = f'''#usda 1.0
    def Mesh "Plain" {{ {_GEOMETRY} }}
    def Mesh "Panel" {{ {_MATERIAL}
        def Mesh "Panel" {{ {_PATCH} }}
        {_GEOMETRY}
    }}'''
    outer, inner = parse_usd_cloth_materials(text)
    assert [outer.mesh.path, inner.mesh.path] == ['/Panel', '/Panel/Panel']
    assert not outer.enabled.any() and inner.enabled[0]
    assert not np.shares_memory(outer.reference, inner.reference)


@pytest.mark.parametrize('old,new', [
    ('(0,2)', '(0,0)'), ('(0,4)', '(-2,0)'), ('(0,4)', '(1,1e-9)'),
    ('(.5,1)', '(.5,0)'), ('(.5,1)', '(0,0)'), ('(.5,1)', '(.5,1e40)'),
    ('[2,0,1]', '[2,0,3]'), ('[2,0,1]', '[1,2]'), ('[1,0,0]', '[1,-1,0]'),
    ('[1,0,0]', '[1,0,2]'), ('[1,0,0]', '[1,0,0,0]'), ('[2,8]', '[2]'),
    ('[6,4]', '[-1,4]'), ('[0,3]', '[1e50,3]'), ('[5,16]', '[5,-1]'),
    ('[false,true]', '[false,1]'), ('[.25,.125]', '[.25,-.125]'), ('[1,.25]', '[-1,.25]'),
    ('(0,1,2,3)', '(0,1,3,2)'), ('(2,1,4,0)', '(1,0,3,2)'), ('(2,1,4,0)', '(2,1,9,0)'),
    ('[(0,1)]', '[(0,2)]'), ('[(0,1)]', '[(1,4)]'), ('[-.125]', '[.125]'),
    ('yieldMax = [.5]', 'yieldMax = [-.5]'), ('[.25]', '[.25,.5]'),
    ('int[] cloth:region', 'float[] cloth:region'), ('[1,0,0]', '[1,0,2147483648]'),
    ('1,0,3, 2', '0,1,3, 2'), ('1,0,3, 2', '1,0,2, 2'), ('cloth:warp =', 'cloth:weft ='),
    ('custom bool[] cloth:enabled = [false,true]', ''), ('custom float[] cloth:yieldMin = [-.125]', ''),
])
def test_invalid_scene(old, new):
    assert old in _PATCH
    with pytest.raises(ValueError):
        _load(_PATCH.replace(old, new))


def test_conflicting_reverse_crease_is_not_last_writer_wins():
    body = _CREASE.replace('[(0,1)]', '[(0,1),(1,0)]').replace('[.25]', '[.25,.75]')
    body = body.replace('[-.125]', '[-.125,-.25]').replace('[.5]', '[.5,1]')
    with pytest.raises(ValueError, match='duplicate crease'):
        _load(_PATCH.replace(_CREASE, body))
