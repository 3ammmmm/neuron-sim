"""Hand-numbered cable scenes and direct consumers of their static tables."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cable.core.cable_scene_layout import CableCurve, build_cable_scene_layout
from neuron_sim.cable.core.cable_axial_step import reference as cable_axial_step
from neuron_sim.cable.core.cable_full_step import reference as cable_full_step
from neuron_sim.cable.core.cable_mass_load import reference as cable_mass_load

ORIGIN = (0, 0, 0)
LINE = CableCurve([ORIGIN, (1, 0, 0), (3, 0, 0)], [2, 4])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check_edges(scene, edges, branches, segments, lengths, areas):
    for table in (scene.edges, scene.branch_id, scene.segment_id, *scene.sample_node):
        assert table.dtype == np.int32
    assert scene.fixed.dtype == np.bool_
    equal(scene.edges, edges)
    equal(scene.branch_id, branches)
    equal(scene.segment_id, segments)
    equal(scene.rest_length, lengths)
    equal(scene.area, areas)


def test_straight_chain(dtype):
    scene = build_cable_scene_layout([LINE], fixed=[(0, 2), (0, 0)], dtype=dtype)
    check_edges(scene, [[0, 1], [1, 2]], [0, 0], [0, 1], [1, 2], [2, 4])
    equal(scene.reference_position, LINE.points)
    equal(scene.sample_node[0], [0, 1, 2])
    equal(scene.fixed, [True, False, True])
    for table in (scene.area, scene.rest_length, scene.reference_position):
        assert table.dtype == dtype


def test_spatial_lengths(dtype):
    curve = CableCurve([ORIGIN, (1, 2, 3), (-1, 5, 7)], 2)
    scene = build_cable_scene_layout([curve], dtype=dtype)
    expected = np.sqrt([14., 29.])
    if dtype == np.float32:
        bound = 16 * np.finfo(np.float32).eps * (1 + expected)
        ratio = np.abs(scene.rest_length - expected) / bound
        assert ratio.max() <= 1
    else:
        equal(scene.rest_length, expected)
    position = scene.reference_position[None]
    result = cable_axial_step.run(position, np.zeros_like(position), 1, scene.edges, scene.rest_length,
                                  scene.area, 0, 0, 0.125)
    equal(result.tension, [[0, 0]])


@pytest.mark.parametrize('reverse', [False, True])
def test_closed_direction_and_full_step(dtype, reverse):
    samples = [ORIGIN, (0, 3, 0), (0, 3, 4)]
    if reverse:
        samples = [samples[0], samples[2], samples[1]]
    scene = build_cable_scene_layout([CableCurve(samples, [1, 2, 4], True)], fixed=[(0, 0)], dtype=dtype)
    lengths = [5, 4, 3] if reverse else [3, 4, 5]
    check_edges(scene, [[0, 1], [1, 2], [2, 0]], [0]*3, [0, 1, 2], lengths, [1, 2, 4])
    equal(scene.reference_position, samples)
    equal(scene.fixed, [True, False, False])
    position = scene.reference_position[None]
    result = cable_full_step.run(position, np.zeros_like(position), 1, scene.edges, scene.rest_length,
                                 scene.area, 2, scene.reference_position, 3, 0, 0.125, fixed=scene.fixed)
    equal(result.tension, [[0, 0, 0]])
    equal(result.position, position)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_y_junction(dtype, nenv):
    curves = [CableCurve([(0, -2, 0), ORIGIN], 2), CableCurve([ORIGIN, (3, 4, 0)], 4),
              CableCurve([(-3, 4, 0), ORIGIN], 6)]
    ties = [((2, 1), (1, 0)), ((1, 0), (0, 1))]
    scene = build_cable_scene_layout(curves, ties, [(2, 1)], dtype=dtype)
    check_edges(scene, [[0, 1], [1, 2], [3, 1]], [0, 1, 2], [0, 0, 0], [2, 5, 5], [2, 4, 6])
    equal(scene.reference_position, [(0, -2, 0), ORIGIN, (3, 4, 0), (-3, 4, 0)])
    equal(scene.sample_node, [[0, 1], [1, 2], [3, 1]])
    equal(scene.fixed, [False, True, False, False])
    position = np.broadcast_to(scene.reference_position, (nenv, 4, 3)).copy()
    mass = cable_mass_load.run(scene.reference_position, position, scene.edges, scene.area, fixed=scene.fixed)
    equal(mass.node_mass, np.tile([2, 27, 10, 15], (nenv, 1)))
    equal(mass.inv_mass[:, 1], 0)

    def advance():
        return cable_axial_step.run(position, np.zeros_like(position), mass.inv_mass, scene.edges,
                                    scene.rest_length, scene.area, 0, 0, 0.25, fixed=scene.fixed)

    relaxed = advance()
    equal(relaxed.tension, np.zeros((nenv, 3)))
    equal(relaxed.node_force, 0)
    position[-1, 0, 1] = -3
    stretched = advance()
    equal(stretched.tension[-1], [2, 0, 0])
    equal(stretched.tension[:-1], 0)
    equal(stretched.node_force[-1, 1], [0, -2, 0])
    equal(stretched.position[:, 1], 0)


def test_crossing_and_coincident_endpoints_stay_separate(dtype):
    curves = [CableCurve([(-2, 0, 0), ORIGIN, (2, 0, 0)], 1),
              CableCurve([(0, -1, 0), ORIGIN, (0, 3, 0)], [2, 3]), CableCurve([(2, 0, 0), (2, 0, 4)], 5)]
    scene = build_cable_scene_layout(curves, fixed=[(0, 2)], dtype=dtype)
    check_edges(scene, [[0, 1], [1, 2], [3, 4], [4, 5], [6, 7]], [0, 0, 1, 1, 2],
                [0, 1, 0, 1, 0], [2, 2, 1, 3, 4], [1, 1, 2, 3, 5])
    equal(scene.reference_position, np.concatenate([curve.points for curve in curves]))
    equal(scene.fixed, [False, False, True, False, False, False, False, False])


def test_disjoint_groups_at_same_position():
    ties = [((3, 0), (0, 0)), ((1, 0), (2, 0))]
    scene = build_cable_scene_layout([LINE]*4, ties, [(3, 0)])
    equal(scene.sample_node, [[0, 1, 2], [3, 4, 5], [3, 6, 7], [0, 8, 9]])
    equal(np.flatnonzero(scene.fixed), [0])


def test_explicit_closure_preserves_both_source_indices():
    curve = CableCurve([ORIGIN, (3, 0, 0), (3, 4, 0), ORIGIN], 1)
    separate = build_cable_scene_layout([curve])
    equal(separate.edges[-1], [2, 3])
    joined = build_cable_scene_layout([curve], [((0, 3), (0, 0))], [(0, 3)])
    equal(joined.sample_node[0], [0, 1, 2, 0])
    equal(joined.fixed, [True, False, False])
    check_edges(joined, [[0, 1], [1, 2], [2, 0]], [0]*3, [0, 1, 2], [3, 4, 5], [1]*3)


def test_snapshot(dtype):
    points = np.array(LINE.points, dtype=dtype)
    area = np.array(LINE.area, dtype=dtype)
    scene = build_cable_scene_layout([CableCurve(points, area)], dtype=dtype)
    points[:] = area[:] = 0
    equal(scene.reference_position, LINE.points)
    equal(scene.area, LINE.area)


def test_empty_scene(dtype):
    scene = build_cable_scene_layout([], dtype=dtype)
    assert scene.reference_position.shape == (0, 3)
    assert scene.edges.shape == (0, 2)
    assert scene.sample_node == ()
    assert scene.area.shape == scene.rest_length.shape == scene.fixed.shape == (0,)


@pytest.mark.parametrize(('curve', 'message'), [
    (CableCurve([ORIGIN], 1), 'n >= 2'),
    (CableCurve([ORIGIN, (1, 0, 0)], 1, True), 'n >= 3'),
    (CableCurve([[0, 0], [1, 1]], 1), 'expected'),
    (CableCurve([ORIGIN, (np.inf, 1, 2)], 1), 'sample 1: nonfinite'),
    (CableCurve([ORIGIN, (1, 0, 0), (1, 0, 0)], 1), 'segment 1: zero'),
    (CableCurve([ORIGIN, (1, 0, 0), ORIGIN], 1, True), 'segment 2: zero'),
    (CableCurve(LINE.points, [1]), 'expected scalar area'),
    (CableCurve(LINE.points, [1, np.nan]), 'segment 1: area'),
    (CableCurve(LINE.points, [0, 2]), 'segment 0: area'),
    (CableCurve(LINE.points, -1), 'segment 0: area'),
    (CableCurve(LINE.points, 1, 1), 'closed must be boolean'),
])
def test_invalid_curve(curve, message):
    with pytest.raises(ValueError, match=f'curve 1.*{message}'):
        build_cable_scene_layout([LINE, curve])


@pytest.mark.parametrize(('pair', 'message'), [
    (((0, 0), (1, 2)), 'conflicting reference positions'),
    (((1, 0), (1, 0)), 'self connection'),
    (((0, 0), (2, 0)), 'unknown curve 2'),
    (((-1, 0), (1, 0)), 'unknown curve -1'),
    (((0, 1), (1, 0)), 'curve 0 sample 1'),
    (((0, 0), (1, -1)), 'curve 1 sample -1'),
    (((0, 0), (1, 3)), 'curve 1 sample 3'),
    (((0, 0), (True, 0)), 'integer'),
    (((0, 0), (1, 0.0)), 'integer'),
    (((0, 0), (1,)), 'integer'),
    (((0, 0),), 'two endpoints'),
])
def test_bad_tie_after_valid_tie(pair, message):
    with pytest.raises(ValueError, match=f'connection 1: .*{message}'):
        build_cable_scene_layout([LINE, LINE], [((0, 0), (1, 0)), pair])


def test_bad_fixed_endpoint():
    with pytest.raises(ValueError, match='fixed 1: curve 0 sample 1'):
        build_cable_scene_layout([LINE], fixed=[(0, 0), (0, 1)])


def test_rounding_cannot_hide_connection_conflict():
    curve = CableCurve([(3 + 2**-30, 0, 0), (4, 0, 0)], 1)
    with pytest.raises(ValueError, match='connection 0: conflicting'):
        build_cable_scene_layout([LINE, curve], [((0, 2), (1, 0))], dtype=np.float32)


def test_segment_collapsed_in_output_precision():
    curve = CableCurve([(3, 0, 0), (3 + 2**-30, 0, 0)], 1)
    with pytest.raises(ValueError, match='curve 0 segment 0: zero'):
        build_cable_scene_layout([curve], dtype=np.float32)
