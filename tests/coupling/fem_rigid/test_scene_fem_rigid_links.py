"""Analytic material coordinates and independent rigid-frame reconstruction."""

import mujoco
import numpy as np
import pytest

from neuron_sim.coupling.fem_rigid.scene_fem_rigid_links import parse_fem_rigid_links


@pytest.fixture
def scene():
    return {
        'bodies': {'arm': {'xpos': [2, 1, -1], 'xquat': [1, 0, 0, 0]}},
        'assets': {'foam': {
            'reference': [[3, -2, 3], [1, -2, 11], [-1, -2, 3], [1, -2, 3], [1, 2, 3]],
            'tets': [[3, 0, 4, 1], [3, 4, 2, 1]],
        }},
        'links': [{'body': 'arm', 'asset': 'foam', 'tet': 0, 'point': [1.5, -1.5, 6]}],
    }


def _check(actual, expected):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    ratio = np.abs(actual - expected) / (16 * np.finfo(np.float32).eps * (1 + np.abs(expected)))
    assert ratio.max() <= 1


@pytest.mark.parametrize('quat', [[1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 1], [-2, 1, 3, -4]])
@pytest.mark.parametrize('by_weights', [False, True])
def test_reconstruct(scene, quat, by_weights):
    body = scene['bodies']['arm']
    body['xquat'] = (quat / np.linalg.norm(quat)).astype(np.float32)
    weights = np.array([0.25, 0.25, 0.125, 0.375])
    point = np.array([1.5, -1.5, 6.0])
    if by_weights:
        link = scene['links'][0]
        del link['point']
        link['weights'] = weights.tolist()
    result, = parse_fem_rigid_links(scene)
    assert (result.body_id, result.asset, result.tet) == (0, 'foam', 0)
    assert result.nodes.dtype == np.int32
    np.testing.assert_array_equal(result.nodes, [3, 0, 4, 1])
    assert result.weights.dtype == result.point.dtype == result.local_anchor.dtype == np.float32
    _check(result.weights, weights)
    _check(result.point, point)
    vertices = np.asarray(scene['assets']['foam']['reference'])[result.nodes]
    _check(result.weights @ vertices, point)
    rotation = np.empty(9)
    unit = body['xquat'].astype(np.float64)
    mujoco.mju_quat2Mat(rotation, unit / np.linalg.norm(unit))
    rotation = rotation.reshape(3, 3)
    _check(result.local_anchor, rotation.T @ (point - body['xpos']))
    _check(body['xpos'] + rotation @ result.local_anchor, point)


@pytest.mark.parametrize('slot', range(4))
def test_vertices(scene, slot):
    point = [[1, -2, 3], [3, -2, 3], [1, 2, 3], [1, -2, 11]][slot]
    scene['links'][0]['point'] = point
    result, = parse_fem_rigid_links(scene)
    np.testing.assert_array_equal(result.weights, np.eye(4)[slot])
    np.testing.assert_array_equal(result.local_anchor, np.subtract(point, [2, 1, -1]))


def test_order_and_asset_local_nodes(scene):
    scene['bodies']['base'] = {'xpos': [10, 0, 0], 'xquat': [0, 0, 0, 1]}
    mesh = scene['assets']['foam']
    scene['assets']['pad'] = {'reference': np.add(mesh['reference'], [10, 0, 0]), 'tets': mesh['tets']}
    scene['links'].insert(0, {'body': 'base', 'asset': 'pad', 'tet': 1, 'point': [10, -1, 5]})
    scene['links'].append(dict(scene['links'][1]))
    first, second, third = parse_fem_rigid_links(scene)
    assert [(item.body_id, item.asset, item.tet) for item in (first, second, third)] == [
        (1, 'pad', 1), (0, 'foam', 0), (0, 'foam', 0),
    ]
    np.testing.assert_array_equal(first.nodes, [3, 4, 2, 1])
    np.testing.assert_array_equal(first.weights, [0, 0.25, 0.5, 0.25])
    np.testing.assert_array_equal(first.local_anchor, [0, 1, 5])
    np.testing.assert_array_equal(second.local_anchor, [-0.5, -2.5, 7])
    second.nodes[:] = 0
    np.testing.assert_array_equal(third.nodes, [3, 0, 4, 1])
    assert mesh['tets'][0] == [3, 0, 4, 1]


@pytest.mark.parametrize('scale', [1e-6, 1.0, 1e6])
def test_skew_cell(scene, scale):
    scene['assets']['foam'] = {
        'reference': np.array([[0, 0, 0], [2, 1, 0], [0, 3, 1], [1, 0, 4]]) * scale,
        'tets': [[0, 1, 2, 3]],
    }
    scene['links'][0]['point'] = np.array([0.8, 1.1, 1.9]) * scale
    result, = parse_fem_rigid_links(scene)
    _check(result.weights, [0.1, 0.2, 0.3, 0.4])
    _check(result.point, np.array([0.8, 1.1, 1.9]) * scale)


def test_no_links(scene):
    scene['links'].clear()
    assert parse_fem_rigid_links(scene) == []


def test_decimal_weights(scene):
    weights = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    scene['links'] = [{'body': 'arm', 'asset': 'foam', 'tet': 0, 'weights': weights}]
    result, = parse_fem_rigid_links(scene)
    _check(result.weights, [0.1, 0.2, 0.3, 0.4])
    _check(result.point, [1.4, -0.8, 6.2])
    _check(result.local_anchor, [-0.6, -1.8, 7.2])
    assert not np.shares_memory(result.weights, weights)


@pytest.mark.parametrize('row', [
    [3, 4, 0, 1], [3, 0, 4, 4], [3, 0, 4, 2], [3, 0, 4, -1], [3, 0, 4, 5],
    [3, 0, 4], [3, 0, 4, 1.0], [3, 0, 4, True], [3, 0, 4, 2**32 + 1],
])
def test_bad_topology(scene, row):
    scene['assets']['foam']['tets'] = [row]
    with pytest.raises(ValueError, match='tet'):
        parse_fem_rigid_links(scene)


def test_nearly_flat(scene):
    scene['assets']['foam']['reference'][1] = [2, -1, 3.0000005]
    with pytest.raises(ValueError, match='degenerate'):
        parse_fem_rigid_links(scene)


@pytest.mark.parametrize('weights', [
    [0.1, 0.2, 0.3], [0, 0, 0, 0], [0.4, 0.3, 0.2, 0.2], [-0.1, 0.5, 0.3, 0.3],
    [np.nan, 0, 0, 1], [0, np.inf, 0, 0], ['1', '0', '0', '0'],
])
def test_bad_weights(scene, weights):
    link = scene['links'][0]
    del link['point']
    link['weights'] = weights
    with pytest.raises(ValueError, match='weights'):
        parse_fem_rigid_links(scene)


@pytest.mark.parametrize(('key', 'value'), [
    ('body', 'foam'), ('asset', 'arm'), ('asset', None), ('tet', -1), ('tet', 2), ('tet', True),
    ('tet', 0.0), ('tet', 1), ('point', [3, 2, 11]), ('point', [1, 2]), ('point', [1, np.inf, 3]),
    ('weights', [0.25] * 4),
])
def test_bad_link(scene, key, value):
    scene['links'][0][key] = value
    with pytest.raises(ValueError):
        parse_fem_rigid_links(scene)


@pytest.mark.parametrize(('key', 'value'), [
    ('xpos', [0, np.nan, 0]), ('xquat', [0, 0, 0, 0]), ('xquat', [2, 0, 0, 0]),
    ('xquat', [1, 0, 0]), ('xquat', [1, 0, 0, np.inf]),
])
def test_bad_pose(scene, key, value):
    scene['bodies']['arm'][key] = value
    with pytest.raises(ValueError, match=key):
        parse_fem_rigid_links(scene)


def test_nonfinite_reference(scene):
    scene['assets']['foam']['reference'][2][1] = np.nan
    with pytest.raises(ValueError, match='reference'):
        parse_fem_rigid_links(scene)
