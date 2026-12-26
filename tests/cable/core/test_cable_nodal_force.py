"""Node-first and analytic checks for cable endpoint accumulation.
"""

import json

import numpy as np
import pytest

from neuron_sim.cable.core.cable_axial_force import reference as cable_axial_force
from neuron_sim.cable.core.cable_nodal_force import run
from tests.support.mujoco_reference import metrics

RULE = json.loads((metrics.assets_dir() / 'tolerances.json').read_text())['segments']['passive']['*']['qfrc_spring']


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(result, expected, counts, dtype):
    np.testing.assert_array_equal(result.contribution_count, np.asarray(counts, dtype=np.int32), strict=True)
    actual = result.node_force
    assert actual.dtype == dtype
    assert actual.shape == expected.shape
    if dtype == np.float64:
        np.testing.assert_array_equal(actual, expected, strict=True)
    else:
        error = np.abs(actual - expected) / (np.abs(expected) + RULE['floor'])
        assert error.max() <= RULE['float32']
        np.testing.assert_array_equal(actual[result.contribution_count == 0], 0)


def check_frame(edges, start, end, valid, nnode):
    expected = np.zeros((len(start), nnode, 3), dtype=np.float64)
    counts = np.zeros(expected.shape[:2], dtype=np.int32)
    for env in range(len(start)):
        for node in range(nnode):
            for edge in np.flatnonzero(valid[env]):
                if edges[edge, 0] == node:
                    expected[env, node] += start[env, edge]
                    counts[env, node] += 1
                if edges[edge, 1] == node:
                    expected[env, node] += end[env, edge]
                    counts[env, node] += 1
    result = run(edges, start, end, valid, nnode)
    check(result, expected, counts, start.dtype)
    return result


@pytest.mark.parametrize('reverse', [False, True])
def test_asymmetric_single_edge(dtype, reverse):
    edges = np.array([[1, 0] if reverse else [0, 1]])
    start = np.array([[[3, -2, 5]]], dtype=dtype)
    end = np.array([[[7, 0, -1]]], dtype=dtype)
    expected = [[[7, 0, -1], [3, -2, 5]]] if reverse else [[[3, -2, 5], [7, 0, -1]]]
    check(run(edges, start, end, True, 2), np.array(expected, dtype=float), [[1, 1]], dtype)


def test_spring_corner_fixed_ends(dtype):
    positions = np.array([[[0, 0, 0], [2, 0, 0], [2, 0, 3]]], dtype=dtype)
    edges = np.array([[0, 1], [1, 2]])
    loads = cable_axial_force.run(positions[:, :-1], positions[:, 1:], [1, 4], [3, 2], True)
    result = check_frame(edges, loads.force_start, loads.force_end, loads.edge_valid, 3)
    expected = np.array([[[3, 0, 0], [-3, 0, -2], [0, 0, 2]]], dtype=float)
    check(result, expected, [[1, 2, 1]], dtype)


def test_shuffled_chain(dtype):
    edges = np.array([[4, 2], [6, 1], [2, 6], [1, 0]])
    start = np.array([[[1, 0, 2], [0, 0, 0], [3, -2, 1], [4, 2, 1]]], dtype=dtype)
    end = np.array([[[-3, 2, -1], [1, 3, 5], [2, 1, 0], [-2, -3, 1]]], dtype=dtype)
    result = check_frame(edges, start, end, np.ones((1, 4), dtype=bool), 7)
    expected = [[-2, -3, 1], [5, 5, 6], [0, 0, 0], [0, 0, 0], [1, 0, 2], [0, 0, 0], [2, 1, 0]]
    check(result, np.array([expected], dtype=float), [[1, 2, 2, 0, 1, 0, 2]], dtype)


@pytest.mark.parametrize('nedge', [0, 2])
def test_no_valid_edges(dtype, nedge):
    edges = np.array([[2, 1], [1, 0]])[:nedge]
    start = np.full((1, nedge, 3), np.nan, dtype=dtype)
    result = run(edges, start, -start, False, 4)
    check(result, np.zeros((1, 4, 3)), [[0, 0, 0, 0]], dtype)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_node_next_frame(dtype, nenv):
    edges = np.array([[5, 1], [3, 5], [5, 7], [0, 5], [7, 3]])
    rng = np.random.default_rng(4004)
    start, end = rng.standard_normal((2, nenv, len(edges), 3)).astype(dtype)
    valid = (np.arange(nenv)[:, None] + np.arange(len(edges))) % 3 != 0
    valid[-1] = [True, True, True, True, False]
    first = check_frame(edges, start, end, valid, 9)
    valid[-1, 0] = False
    second = check_frame(edges, start, end, valid, 9)
    np.testing.assert_array_equal(first.node_force[:-1], second.node_force[:-1])
    np.testing.assert_array_equal(first.contribution_count[-1, [5, 1]], [4, 1])
    np.testing.assert_array_equal(second.contribution_count[-1, [5, 1]], [3, 0])
    np.testing.assert_array_equal(second.node_force[-1, 1], 0)
