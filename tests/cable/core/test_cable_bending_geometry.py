"""Analytic and rigid-frame checks for cable geometry, then the float32 kernel against the reference.

The kernel cases cover independent polyline checks and float32 comparisons on both NKI simulators.
"""

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.cable.core.cable_bending_geometry.reference import run
from neuron_sim.cable.core.cable_bending_geometry.reference import run as reference

TRIPLE = np.array([[0, 1], [1, 2]], dtype=np.int32)
PATHS = ((0, 1, 2, 3), (4, 5, 6), (7, 8, 9))
EDGES = np.array([[1, 2], [5, 6], [7, 8], [0, 1], [4, 5], [2, 3], [8, 9]])
POINTS = np.array([
    [0, 0, 0], [2, 1, -1], [1, 4, 0], [1, 5, 4],
    [1, 5, 4], [2, 5, 4], [2, 5, 1],
    [0, 0, 0], [0, 2, 0], [0, -1, 0],
])


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=8 * np.finfo(actual.dtype).eps)


@pytest.mark.parametrize('last, angle, axis', [
    pytest.param([5, 0, 0], 0, [0, 0, 0], id='straight'),
    pytest.param([2, 3, 0], math.pi / 2, [0, 0, 1], id='right'),
    pytest.param([2, -3, 0], math.pi / 2, [0, 0, -1], id='clockwise'),
    pytest.param([1, 1, 0], 3 * math.pi / 4, [0, 0, 1], id='obtuse'),
    pytest.param([3, 0, 1], math.pi / 4, [0, -1, 0], id='acute'),
    pytest.param([-1, 0, 0], math.pi, [0, 0, 0], id='fold'),
    pytest.param([2, 0, 0], 0, [0, 0, 0], id='zero'),
])
def test_reference_triple(dtype, last, angle, axis):
    position = np.array([[[0, 0, 0], [2, 0, 0], last]], dtype=dtype)
    with np.errstate(all='raise'):
        result = run(position, TRIPLE)
    for field in (result.edge_length, result.tangent, result.angle, result.direction):
        assert field.dtype == dtype
        assert np.isfinite(field).all()
    assert result.edge_valid.dtype == result.direction_valid.dtype == np.bool_
    delta = np.array(last) - [2, 0, 0]
    length = math.hypot(*delta)
    close(result.edge_length, [[2, length]])
    np.testing.assert_array_equal(result.edge_valid, [[True, length > 0]])
    close(result.tangent, [[[1, 0, 0], delta / (length or 1)]])
    close(result.angle, [[0, angle, 0]])
    close(result.direction, [[[0, 0, 0], axis, [0, 0, 0]]])
    np.testing.assert_array_equal(result.direction_valid, [[False, any(axis), False]])


def test_reference_reversed_numbering(dtype):
    position = np.array([[[0, 0, 0], [2, 0, 0], [2, 3, 0]]], dtype=dtype)
    result = run(position, TRIPLE[::-1, ::-1])
    close(result.edge_length, [[3, 2]])
    close(result.tangent, [[[0, -1, 0], [-1, 0, 0]]])
    close(result.angle, [[0, math.pi / 2, 0]])
    close(result.direction[0, 1], [0, 0, -1])


def test_zero_edge_breaks_both_turns(dtype):
    position = np.array([[[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]]], dtype=dtype)
    result = run(position, np.array([[0, 1], [1, 2], [2, 3], [3, 4]]))
    np.testing.assert_array_equal(result.edge_valid, [[True, False, True, True]])
    close(result.angle, [[0, 0, 0, math.pi / 2, 0]])
    np.testing.assert_array_equal(result.direction_valid, [[False, False, False, True, False]])
    np.testing.assert_array_equal(result.direction[0, :3], 0)
    close(result.direction[0, 3], [1, 0, 0])


def test_reference_separate_cables(dtype):
    result = run(POINTS[None].astype(dtype), EDGES)
    ends = [0, 3, 4, 6, 7, 9]
    np.testing.assert_array_equal(result.angle[0, ends], 0)
    np.testing.assert_array_equal(result.direction[0, ends], 0)
    assert not result.direction_valid[0, ends].any()
    for index, (start, end) in enumerate(EDGES):
        delta = POINTS[end] - POINTS[start]
        close(result.edge_length[0, index], math.hypot(*delta))
        close(result.tangent[0, index], delta / math.hypot(*delta))
    for path in PATHS:
        for prev, node, following in zip(path, path[1:], path[2:], strict=False):
            left = POINTS[node] - POINTS[prev]
            right = POINTS[following] - POINTS[node]
            dot = left @ right
            cross = np.cross(left, right)
            angle = math.acos(dot / (math.hypot(*left) * math.hypot(*right)))
            close(result.angle[0, node], angle)
            assert result.direction_valid[0, node] == bool(cross.any())
            close(result.direction[0, node], cross / (math.hypot(*cross) or 1))


def test_reference_common_rotations(dtype):
    rng = np.random.default_rng(1907)
    rotations = np.empty((129, 9))
    for matrix in rotations:
        quat = rng.standard_normal(4)
        mujoco.mju_quat2Mat(matrix, quat / np.linalg.norm(quat))
    frames = rotations.reshape(-1, 3, 3).transpose(0, 2, 1)
    base = run(POINTS[None].astype(dtype), EDGES)
    rotated = run((POINTS @ frames).astype(dtype), EDGES)
    for actual, original in zip(rotated, base, strict=True):
        if actual.dtype == np.bool_:
            np.testing.assert_array_equal(actual, np.broadcast_to(original, actual.shape))
        elif actual.ndim == 3:
            close(actual, original @ frames)
        else:
            close(actual, np.broadcast_to(original, actual.shape))


def test_reference_single_environment_frame(dtype):
    position = np.tile(POINTS.astype(dtype), (7, 1, 1))
    position[2, 1] = position[2, 0]
    before = run(position, EDGES)
    position[3] = position[3][:, [1, 2, 0]] + [1, -2, 3]
    after = run(position, EDGES)
    assert not after.edge_valid[2, 3] and after.edge_valid[3, 3]
    for actual, original in zip(after, before, strict=True):
        unchanged = np.arange(7) != 3
        np.testing.assert_array_equal(actual[unchanged], original[unchanged])
        expected = original[3][:, [1, 2, 0]] if actual.ndim == 3 else original[3]
        if actual.dtype == np.bool_:
            np.testing.assert_array_equal(actual[3], expected)
        else:
            close(actual[3], expected)


def check(actual, expected):
    for got, want in zip(actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        if want.dtype == np.bool_:
            np.testing.assert_array_equal(got, want)
        else:
            assert got.dtype == np.float32 and np.isfinite(got).all()
            close(got, want)


def simulate(position, edges):
    from neuron_sim.cable.core.cable_bending_geometry import kernel as cable

    result = cable.run(position, edges)
    check(result, reference(position, edges))
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('last, angle, axis', [
    pytest.param([5, 0, 0], 0, [0, 0, 0], id='straight'),
    pytest.param([2, 3, 0], math.pi / 2, [0, 0, 1], id='right'),
    pytest.param([2, -3, 0], math.pi / 2, [0, 0, -1], id='clockwise'),
    pytest.param([1, 1, 0], 3 * math.pi / 4, [0, 0, 1], id='obtuse'),
    pytest.param([3, 0, 1], math.pi / 4, [0, -1, 0], id='acute'),
    pytest.param([-1, 0, 0], math.pi, [0, 0, 0], id='fold'),
    pytest.param([2, 0, 0], 0, [0, 0, 0], id='zero'),
])
def test_kernel_triple(last, angle, axis):
    position = np.array([[[0, 0, 0], [2, 0, 0], last]], np.float32)
    result = simulate(position, TRIPLE)
    delta = np.array(last) - [2, 0, 0]
    length = math.hypot(*delta)
    close(result.edge_length, [[2, length]])
    close(result.tangent, [[[1, 0, 0], delta / (length or 1)]])
    close(result.angle, [[0, angle, 0]])
    close(result.direction, [[[0, 0, 0], axis, [0, 0, 0]]])
    np.testing.assert_array_equal(result.edge_valid, [[True, length > 0]])
    np.testing.assert_array_equal(result.direction_valid, [[False, any(axis), False]])


@pytest.mark.simulator
@pytest.mark.parametrize('multiple', [3, 4, 5])
def test_collinear_threshold(multiple):
    offset = multiple * np.finfo(np.float32).eps
    position = np.array([[[0, 0, 0], [1, 0, 0], [0, offset, 0]]], np.float32)
    result = simulate(position, TRIPLE)
    assert result.direction_valid[0, 1] == (multiple > 4)
    close(result.direction[0, 1], [0, 0, int(multiple > 4)])


@pytest.mark.simulator
def test_kernel_reversed_numbering():
    position = np.array([[[0, 0, 0], [2, 0, 0], [2, 3, 0]]], np.float32)
    result = simulate(position, TRIPLE[::-1, ::-1])
    close(result.tangent, [[[0, -1, 0], [-1, 0, 0]]])
    close(result.direction[0, 1], [0, 0, -1])


@pytest.mark.simulator
def test_kernel_separate_cables():
    result = simulate(POINTS[None].astype(np.float32), EDGES)
    ends = [node for path in PATHS for node in (path[0], path[-1])]
    close(result.angle[0, ends], np.zeros(len(ends)))
    close(result.direction[0, ends], np.zeros((len(ends), 3)))
    assert not result.direction_valid[0, ends].any()
    for index, (start, end) in enumerate(EDGES):
        delta = POINTS[end] - POINTS[start]
        close(result.edge_length[0, index], math.hypot(*delta))
        close(result.tangent[0, index], delta / math.hypot(*delta))
    for path in PATHS:
        for prev, node, following in zip(path, path[1:], path[2:], strict=False):
            left, right = POINTS[node] - POINTS[prev], POINTS[following] - POINTS[node]
            cross = np.cross(left, right)
            angle = math.acos((left @ right) / (math.hypot(*left) * math.hypot(*right)))
            close(result.angle[0, node], angle)
            close(result.direction[0, node], cross / (math.hypot(*cross) or 1))
            assert result.direction_valid[0, node] == bool(cross.any())


def frames(nenv):
    rng = np.random.default_rng(1907)
    rotations = np.empty((nenv, 9))
    for matrix in rotations:
        quat = rng.standard_normal(4)
        mujoco.mju_quat2Mat(matrix, quat / np.linalg.norm(quat))
    return rotations.reshape(-1, 3, 3).transpose(0, 2, 1)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_kernel_common_rotations(nenv):
    rotation = frames(nenv)
    result = simulate((POINTS @ rotation).astype(np.float32), EDGES)
    base = reference(POINTS[None].astype(np.float32), EDGES)
    for actual, original in zip(result, base, strict=True):
        if actual.dtype == np.bool_:
            np.testing.assert_array_equal(actual, np.broadcast_to(original, actual.shape))
        else:
            close(actual, original @ rotation if actual.ndim == 3 else np.broadcast_to(original, actual.shape))


@pytest.mark.simulator
def test_kernel_single_environment_frame():
    position = np.tile(POINTS.astype(np.float32), (129, 1, 1))
    position[2, 1] = position[2, 0]
    before = simulate(position, EDGES)
    position[128] = position[128][:, [1, 2, 0]] + [1, -2, 3]
    after = simulate(position, EDGES)
    assert not after.edge_valid[2, 3] and after.edge_valid[128, 3]
    for actual, original in zip(after, before, strict=True):
        np.testing.assert_array_equal(actual[:128], original[:128])
        expected = original[128][:, [1, 2, 0]] if actual.ndim == 3 else original[128]
        if actual.dtype == np.bool_:
            np.testing.assert_array_equal(actual[128], expected)
        else:
            close(actual[128], expected)


@pytest.mark.simulator
def test_zero_middle_edge():
    position = np.array([[[0, 0, 0], [1, 1, 1], [1, 1, 1], [1, 0, 1], [0, 0, 1]]], np.float32)
    result = simulate(position, np.array([[0, 1], [1, 2], [2, 3], [3, 4]]))
    close(result.angle, [[0, 0, 0, math.pi / 2, 0]])
    np.testing.assert_array_equal(result.direction_valid, [[False, False, False, True, False]])


@pytest.mark.simulator
@pytest.mark.parametrize('edges', [np.empty((0, 2), int), np.array([[2, 0]])])
def test_no_joint(edges):
    simulate(POINTS[None].astype(np.float32), edges)


@pytest.mark.simulator
def test_no_nodes():
    simulate(np.empty((7, 0, 3), np.float32), np.empty((0, 2), int))


@pytest.mark.simulator
def test_extreme_edge_lengths():
    position = np.array([[[0, 0, 0], [0, 2.**-90, 0], [0, 0, 2.**90]]], np.float32)
    result = simulate(position, TRIPLE)
    assert result.edge_valid.all()
    close(result.direction[0, 1], [1, 0, 0])


@pytest.mark.compiled
def test_compiled_geometry(tmp_path):
    from neuron_sim.cable.core.cable_bending_geometry import kernel as cable
    from tests.support import compiled

    position = (POINTS @ frames(128)).astype(np.float32)
    position[2, 1] = position[2, 0]
    kernel = cable.build(len(POINTS), EDGES)
    compiler = compiled.fresh()
    neff, outputs = compiler.compile_trn2(kernel.function, position[:, None], artifacts_dir=str(tmp_path),
                                          simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    expected = reference(position, EDGES)
    for output, want in zip(outputs, expected, strict=True):
        actual = output.reshape(want.shape)
        if want.dtype == np.bool_:
            assert actual.dtype == np.int32
            np.testing.assert_array_equal(actual, want)
        else:
            close(actual, want)
