"""Hand-labelled tetrahedra and a triangular bipyramid with a neighboring cell."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.cloth.core.scene_cloth_chambers import load_cloth_chambers

POINTS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1], [1, 1, 1]], np.float32)
TRIANGLES = np.array([
    [0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3],
    [0, 1, 4], [1, 2, 4], [2, 0, 4], [1, 2, 5], [2, 3, 5], [3, 1, 5],
], np.int32)
UP = dict(name='up', faces=[(2, 1), (0, -1), (3, 1), (1, 1)], pressure=120000, temperature=310)
DOWN = dict(name='down', faces=[(5, -1), (4, -1), (0, 1), (6, -1)], pressure=90000, temperature=280)
PORT = dict(face=0, source='down', target='up', area=0.125)


def test_double_tetrahedron():
    vent = dict(face=4, source='down', target=None, area=0.25)
    table = load_cloth_chambers(POINTS, TRIANGLES[:7], [UP, DOWN], [PORT, vent])
    assert table.names == ('up', 'down')
    assert_array_equal(table.face_offsets, [0, 4, 8])
    assert_array_equal(table.face_ids, [2, 0, 3, 1, 5, 4, 0, 6])
    assert_array_equal(table.face_signs, [1, -1, 1, 1, -1, -1, 1, -1])
    assert_array_equal(table.face_sides, [[1, 0], [0, -1], [0, -1], [0, -1], [-1, 1], [-1, 1], [-1, 1]])
    assert_array_equal(table.pressure0, [120000, 90000])
    assert_array_equal(table.temperature0, [310, 280])
    assert_array_equal(table.opening_faces, [0, 4])
    assert_array_equal(table.opening_endpoints, [[1, 0], [1, -1]])
    assert_array_equal(table.opening_area, [0.125, 0.25])
    for field in (table.face_offsets, table.face_ids, table.face_signs, table.face_sides,
                  table.opening_faces, table.opening_endpoints):
        assert field.dtype == np.int32
    for field in (table.pressure0, table.temperature0, table.opening_area):
        assert field.dtype == np.float64


def test_combined_bipyramid_and_cap():
    body = dict(UP, name='body', faces=[(1, 1), (4, -1), (2, 1), (5, -1), (3, 1), (6, -1)])
    cap = dict(DOWN, name='cap', faces=[(7, 1), (8, 1), (9, 1), (2, -1)])
    openings = [dict(face=9, source=None, target='cap', area=0.0625),
                dict(face=2, source='cap', target='body', area=0.25)]
    table = load_cloth_chambers(POINTS.astype(float) + 2**30, TRIANGLES, [cap, body], openings)
    assert table.names == ('cap', 'body')
    assert_array_equal(table.face_offsets, [0, 4, 10])
    assert_array_equal(table.face_ids, [7, 8, 9, 2, 1, 4, 2, 5, 3, 6])
    assert_array_equal(table.face_signs, [1, 1, 1, -1, 1, -1, 1, -1, 1, -1])
    assert_array_equal(table.face_sides, [[-1, -1], [1, -1], [1, 0], [1, -1], [-1, 1],
                                         [-1, 1], [-1, 1], [0, -1], [0, -1], [0, -1]])
    assert_array_equal(table.opening_faces, [9, 2])
    assert_array_equal(table.opening_endpoints, [[-1, 0], [0, 1]])
    assert_array_equal(table.opening_area, [0.0625, 0.25])
    assert_array_equal(table.pressure0, [90000, 120000])
    assert_array_equal(table.temperature0, [280, 310])


def test_no_openings_snapshot():
    faces = np.array(UP['faces'], np.int32)
    table = load_cloth_chambers(POINTS, TRIANGLES, [dict(UP, faces=faces)])
    faces[:] = 0
    assert_array_equal(table.face_ids, [2, 0, 3, 1])
    assert_array_equal(table.face_signs, [1, -1, 1, 1])
    assert table.opening_faces.shape == table.opening_area.shape == (0,)
    assert table.opening_endpoints.shape == (0, 2)


@pytest.mark.parametrize('faces,reason', [
    ([], 'empty'), (UP['faces'][:-1], 'unpaired edge'),
    (UP['faces'] + [(2, 1)], 'duplicate'), (UP['faces'] + [(2, -1)], 'duplicate'),
    (UP['faces'] + [(4, -1)], 'non-manifold'),
    ([(2, -1), (0, -1), (3, 1), (1, 1)], 'winding'),
    ([(2, -1), (0, 1), (3, -1), (1, -1)], 'positive signed volume'),
    ([(-1, 1)], 'index'), ([(10, -1)], 'index'), ([(True, 1)], 'index'), ([(1.0, 1)], 'index'),
    ([(0, 0)], 'sign'), ([(0, 2)], 'sign'), ([(0, True)], 'sign'), ([(0, -1.0)], 'sign'),
])
def test_invalid_members(faces, reason):
    with pytest.raises(ValueError, match=reason):
        load_cloth_chambers(POINTS, TRIANGLES, [dict(UP, faces=faces)])


def test_two_outward_cells_on_same_side():
    points = POINTS.copy()
    points[4, 2] = 2
    overlap = dict(DOWN, faces=[(0, -1), (4, 1), (5, 1), (6, 1)])
    with pytest.raises(ValueError, match='opposite signs'):
        load_cloth_chambers(points, TRIANGLES, [UP, overlap])


def test_third_owner():
    with pytest.raises(ValueError, match='opposite signs'):
        load_cloth_chambers(POINTS, TRIANGLES, [UP, DOWN, dict(UP, name='third', faces=[(0, 1)])])


def test_reindexed_membrane():
    triangles = np.vstack([TRIANGLES, [2, 1, 0]])
    alias = dict(DOWN, faces=[(5, -1), (4, -1), (10, -1), (6, -1)])
    with pytest.raises(ValueError, match='duplicate'):
        load_cloth_chambers(POINTS, triangles, [UP, alias])


def test_each_component_must_be_outward():
    points = np.vstack([POINTS, POINTS / 2 + 3])
    triangles = np.vstack([TRIANGLES[:4], TRIANGLES[:4] + 6])
    combined = dict(UP, faces=UP['faces'] + [(4, 1), (5, -1), (6, -1), (7, -1)])
    with pytest.raises(ValueError, match='positive signed volume'):
        load_cloth_chambers(points, triangles, [combined])


@pytest.mark.parametrize('change', [
    {'source': 'missing'}, {'target': 'missing'}, {'source': 'up'}, {'target': None},
    {'face': 1}, {'face': 7}, {'face': -1}, {'face': 10}, {'face': False},
    {'face': 7, 'source': None, 'target': None}, {'area': 0}, {'area': -1}, {'area': np.inf},
])
def test_invalid_opening(change):
    with pytest.raises(ValueError, match='opening|area'):
        load_cloth_chambers(POINTS, TRIANGLES, [UP, DOWN], [dict(PORT, **change)])


@pytest.mark.parametrize('change', [
    {'name': 'up'}, {'name': ' '}, {'pressure': -1}, {'pressure': np.nan}, {'pressure': True},
    {'temperature': 0}, {'temperature': np.inf}, {'temperature': '300'},
])
def test_invalid_chamber(change):
    with pytest.raises(ValueError, match='name|pressure|temperature'):
        load_cloth_chambers(POINTS, TRIANGLES, [UP, dict(DOWN, **change)])


@pytest.mark.parametrize('vertex', [-1, 6, 1])
def test_invalid_triangle(vertex):
    triangles = TRIANGLES.copy()
    triangles[0, 0] = vertex
    with pytest.raises(ValueError, match='vertex|degenerate'):
        load_cloth_chambers(POINTS, triangles, [UP])
