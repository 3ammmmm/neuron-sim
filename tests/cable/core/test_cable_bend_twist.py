"""Closed forms and independent rotational virtual work for cable couples.

Both physical execution paths against the float32 bend-twist reference.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.core.cable_frame_transport import reference as cable_frame_transport
from neuron_sim.cable.core.cable_bend_twist.reference import run
from neuron_sim.cable.core.cable_bend_twist import reference as kernel_reference
from tests.support import compiled

PAIR = np.array([[0, 1], [1, 2]])
MATRIX = np.array([[1.25, -0.25, 0.5], [-0.25, 1.5, -0.375], [0.5, -0.375, 1.]])

EDGES = np.array([[2, 3], [0, 1], [3, 4], [1, 2]])
CASES = [('diagonal', 1), ('coupled', 7), ('straight', 3), ('degenerate', 9), ('preload', 5), ('batch', 129)]


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(actual, expected, dtype, scale=None, difference=False):
    expected = np.asarray(expected, float)
    assert actual.dtype == dtype and actual.shape == expected.shape
    eps = float(np.finfo(dtype).eps)
    if difference and dtype == np.float64:
        eps = eps ** 0.8
    bound = 16 * eps * (1 + (np.abs(expected) if scale is None else scale))
    ratio = np.abs(actual.astype(float) - expected) / bound
    assert ratio.max() <= 1, (ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.mark.parametrize('axis', [0, 1])
@pytest.mark.parametrize('sign', [-1, 1])
def test_bend_drives_twist(dtype, axis, sign):
    outgoing = np.eye(3)[axis] * sign
    position = np.array([[[0, 0, -1], [0, 0, 0], outgoing]], dtype)
    material = [[1, 0, 0], [0, 0, -sign] if axis == 0 else [1, 0, 0]]
    result = run(position, PAIR, material, MATRIX)
    bend = sign * np.sqrt(2)
    check(result.strain[0, 1], np.eye(3)[axis] * bend, dtype)
    check(result.moment[0, 1], MATRIX[:, axis] * bend, dtype)
    check(result.energy[0, 1], MATRIX[axis, axis], dtype)
    check(result.hinge_torque[0, 1] @ outgoing.astype(dtype), MATRIX[2, axis] * bend, dtype)


@pytest.mark.parametrize('rest', [0, 0.375, -0.25])
def test_twist_drives_bend(dtype, rest):
    position = np.array([[[0, 0, 0], [0, 0, 1], [0, 0, 4]]], dtype)
    result = run(position, PAIR, [[1, 0, 0], [0, -1, 0]], MATRIX, [0, 0, rest], [True, False, True])
    delta = -np.pi / 2 - rest
    torque = delta * np.array([0.375, 0.5, 1])
    check(result.energy[0, 1], 0.5 * delta**2, dtype)
    check(result.moment[0, 1], MATRIX[:, 2] * delta, dtype)
    check(result.edge_torque[0], [torque, -torque], dtype)
    check(result.node_torque[0], [torque / 2, np.zeros(3), -torque / 2], dtype)
    np.testing.assert_array_equal(result.reaction, -result.node_torque)


def test_pretwisted_rest(dtype):
    position = np.array([[[0, 0, 0], [0, 0, 1], [0, 0, 2]]], dtype)
    result = run(position, PAIR, [[1, 0, 0], [0, 1, 0]], MATRIX, [0, 0, np.pi / 2], True)
    np.testing.assert_array_equal(result.hinge_valid, [[False, True, False]], strict=True)
    for field in result[2:]:
        np.testing.assert_array_equal(field, 0)


def test_disabled_hinges(dtype):
    position = np.zeros((4, 5, 3), dtype)
    position[..., 2] = [[0, 1, 1, 2, 3], [0, 1, 2, 3, 4], [0, 1, 0, -1, -2], [0, 0, 0, 0, 0]]
    material = np.zeros((4, 4, 3), dtype)
    material[..., 0] = 1
    material[1, 2] = [0, 0, 1]
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4]])
    valid = np.zeros((4, 5), bool)
    valid[0, 3] = valid[1, 1] = valid[2, 2] = valid[2, 3] = True
    with np.errstate(all='raise'):
        result = run(position, edges, material, np.eye(3), [0, 0, -1], True)
    np.testing.assert_array_equal(result.hinge_valid, valid, strict=True)
    np.testing.assert_array_equal(result.energy, 0.5 * valid)
    np.testing.assert_array_equal(result.hinge_torque[~valid], 0)
    np.testing.assert_array_equal(result.edge_torque[0, :2], 0)
    np.testing.assert_array_equal(result.node_torque[0, 2], [0, 0, 0.5])
    np.testing.assert_array_equal(result.reaction, -result.node_torque)


def unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def rotation(axis, angle):
    first, second, third = axis
    skew = np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew


def reference(left, right, matrix, rest):
    relative = left.swapaxes(-2, -1) @ right
    half_cos = np.sqrt((1 + relative[..., 2, 2]) / 2)
    twist = np.arctan2(relative[..., 1, 0] - relative[..., 0, 1], relative[..., 0, 0] + relative[..., 1, 1])
    strain = np.stack((relative[..., 0, 2] / half_cos, relative[..., 1, 2] / half_cos, twist), axis=-1)
    change = strain - rest
    energy = 0.5 * np.einsum('...i,...ij,...j->...', change, matrix, change)
    return strain, energy


def derivative(energy):
    step = np.finfo(float).eps ** 0.2
    return (8 * (energy(step) - energy(-step)) - (energy(2 * step) - energy(-2 * step))) / (12 * step)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_spatial_chain(dtype, count):
    rng = np.random.default_rng(35035)
    rotations = np.array([rotation(axis, rng.uniform(-np.pi, np.pi)) for axis in unit(rng.normal(size=(count, 3)))])
    points = np.array([[0, 0, 0], [0, 0, 2], [1, -1, 3], [3, 0, 4], [4, 1, 4]])
    position = (points @ rotations.transpose(0, 2, 1)).astype(dtype)
    edges = np.array([[2, 3], [0, 1], [3, 4], [1, 2]])
    phase = rng.uniform(-0.65, 0.65, (count, 4)).astype(dtype)
    frames = cable_frame_transport.run(position, edges, rotations[:, None, :, 0], phase)
    rest = rng.uniform(-0.2, 0.2, (count, 5, 3)).astype(dtype)
    matrix = (MATRIX * rng.uniform(0.3, 1, (count, 5, 1, 1))).astype(dtype)
    fixed = rng.random((count, 5)) < 0.4
    result = run(position, edges, frames.director, matrix, rest, fixed)
    valid = np.zeros((count, 5), bool)
    valid[:, 1:4] = True
    np.testing.assert_array_equal(result.hinge_valid, valid, strict=True)
    for field in result[1:5]:
        np.testing.assert_array_equal(field[~valid], 0)
    order = [1, 3, 0, 2]
    tangent = unit(np.diff(position.astype(float), axis=1))
    normal = unit(np.cross(tangent, frames.director[:, order].astype(float)))
    basis = np.stack((np.cross(normal, tangent), normal, tangent), axis=-1)
    left, right = basis[:, :-1], basis[:, 1:]
    stiffness = matrix[:, 1:4].astype(float)
    natural = rest[:, 1:4].astype(float)
    strain, energy = reference(left, right, stiffness, natural)
    check(result.strain[:, 1:4], strain, dtype)
    check(result.energy[:, 1:4], energy, dtype)
    terms = stiffness * (strain - natural)[..., None, :]
    check(result.moment[:, 1:4], terms.sum(-1), dtype, np.abs(terms).sum(-1))

    def component(axis):
        return derivative(lambda angle: reference(left, rotation(axis, angle) @ right, stiffness, natural)[1])

    torque = np.stack([component(axis) for axis in np.eye(3)], axis=-1)
    check(result.hinge_torque[:, 1:4], torque, dtype, difference=True)
    edge = np.zeros((count, 4, 3))
    edge[:, :-1] += torque
    edge[:, 1:] -= torque
    parts = np.pad(np.abs(torque), ((0, 0), (1, 1), (0, 0)))
    check(result.edge_torque[:, order], edge, dtype, parts[:, :-1] + parts[:, 1:], True)
    node = np.zeros_like(position, dtype=float)
    scale = np.zeros_like(node)
    for offset in (0, 1):
        node[:, offset:offset + 4] += edge / 2
        scale[:, offset:offset + 4] += np.abs(edge) / 2
    check(result.node_torque, node, dtype, scale, True)
    check(result.reaction, np.where(fixed[..., None], -node, 0), dtype, scale, True)
    np.testing.assert_array_equal(result.reaction[~fixed], 0)
    np.testing.assert_array_equal(result.reaction[fixed], -result.node_torque[fixed])
    check(result.node_torque.sum(1), np.zeros((count, 3)), dtype, np.abs(node).sum(1))


@pytest.mark.parametrize('diagonal', [[2, 0, 0], [0, 3, 0], [0, 0, 4], [2, 3, 4], [0, 0, 0]])
def test_uncoupled(diagonal):
    angle, spin, azimuth = 0.87, -0.6, 0.39
    swing = rotation(np.array([-np.sin(azimuth), np.cos(azimuth), 0]), angle)
    position = np.array([[[0, 0, -1], [0, 0, 0], swing[:, 2]]])
    material = [[1, 0, 0], swing @ [np.cos(spin), np.sin(spin), 0]]
    rest = [0.2, -0.3, 0.4]
    result = run(position, PAIR, material, np.diag(diagonal), rest)
    chord = 2 * np.sin(angle / 2)
    strain = np.array([chord * np.cos(azimuth), chord * np.sin(azimuth), spin])
    change = strain - rest
    check(result.strain[0, 1], strain, np.float64)
    check(result.moment[0, 1], diagonal * change, np.float64)
    check(result.energy[0, 1], 0.5 * sum(diagonal * change**2), np.float64)
    if not any(diagonal):
        for field in result[2:]:
            np.testing.assert_array_equal(field, 0)


def test_nodal_virtual_work():
    rng = np.random.default_rng(3516)
    frames = np.array([rotation(axis, angle) for axis, angle in zip(
        unit(rng.normal(size=(4, 3))), [0.6, -0.2, 0.9, 0.4], strict=True)])
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4]])
    position = np.vstack((np.zeros(3), frames[:, :, 2].cumsum(axis=0)))
    rest = np.array([0.1, -0.3, 0.2])
    result = run(position[None], edges, frames[:, :, 0], MATRIX, rest)
    direction = unit(rng.normal(size=(5, 3)))
    spins = (direction[:-1] + direction[1:]) / 2

    def energy(step):
        moved = np.array([rotation(unit(spin), step * np.linalg.norm(spin)) @ frame
                          for spin, frame in zip(spins, frames, strict=True)])
        return reference(moved[:-1], moved[1:], MATRIX, rest)[1].sum()

    check(np.sum(result.node_torque[0] * direction), -derivative(energy), np.float64, difference=True)


def test_rigid_rotation(dtype):
    transform = rotation(unit(np.array([1., -2., 3.])), 1.13)
    position = np.array([[0, 0, -1], [0, 0, 0], [1, 0, 0]]) @ transform.T
    material = np.array([[1, 0, 0], [0, 0, -1]]) @ transform.T
    result = run(position[None].astype(dtype), PAIR, material, MATRIX, fixed=True)
    check(result.strain[0, 1], [np.sqrt(2), 0, 0], dtype)
    check(result.energy[0, 1], 1.25, dtype)
    torque = transform @ [np.sqrt(2) / 2, 1.25, np.sqrt(2) / 2 - 0.5]
    check(result.edge_torque[0], [torque, -torque], dtype)
    check(result.reaction[0], [-torque / 2, np.zeros(3), torque / 2], dtype)


@pytest.mark.parametrize('bad', [np.triu(MATRIX), np.diag([1, -1, 1]), np.full((3, 3), np.nan)])
def test_invalid_stiffness(bad):
    with pytest.raises(ValueError, match='stiffness'):
        run(np.zeros((1, 3, 3)), PAIR, [1, 0, 0], bad)


def frame(case, count):
    rng = np.random.default_rng(135)
    points = [[0, 0, 0], [1, 0, 0], [1.8, .6, 0], [2.4, .6, .8], [3.4, .6, .8]]
    position = np.tile(np.array(points, np.float32), (count, 1, 1))
    material = np.tile(np.array([[0, 1, 0], [0, 0, 1], [0, 1, 1], [0, 1, 2]], np.float32), (count, 1, 1))
    stiffness = np.array([[1.5, -.25, .4], [-.25, 1., -.3], [.4, -.3, 1.25]], np.float32)
    if case == 'diagonal':
        stiffness = np.diag(stiffness.diagonal())
    if case in ('straight', 'preload'):
        position[:, :, 0] = np.arange(5)
        position[:, :, 1:] = 0
    if case == 'preload':
        material[:] = [0, 1, 0]
    if case == 'degenerate':
        position[::3, 2] = position[::3, 1]
        position[1::3, 2] = position[1::3, 0]
        material[2, 1] = [1, 0, 0]
        material[5, 0] = 0
    if case in ('batch', 'coupled'):
        position += rng.uniform(-.08, .08, position.shape).astype(np.float32)
        material += rng.uniform(-.2, .2, material.shape).astype(np.float32)
        material[-1, 0] = 0
    nodes = position.shape[:2]
    matrix = stiffness * rng.uniform(.6, 1.4, (*nodes, 1, 1)).astype(np.float32)
    rest = rng.uniform(-.3, .3, position.shape).astype(np.float32)
    fixed = rng.random(nodes) < .5
    fixed[:, 0] = True
    return position, EDGES, material, matrix, rest, fixed


def compare(actual, expected):
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        if name == 'hinge_valid':
            np.testing.assert_array_equal(got, want)
            continue
        assert np.isfinite(got).all()
        if name in ('strain', 'moment', 'energy', 'hinge_torque'):
            np.testing.assert_array_equal(got[~expected.hinge_valid], 0)
        if name == 'reaction':
            np.testing.assert_array_equal(got[~want.any(axis=-1)], 0)
        scale = np.abs(want.astype(np.float64))
        if name == 'edge_torque':
            scale = sum(np.abs(expected.hinge_torque[:, indices].astype(np.float64)) for indices in EDGES.T)
        if name in ('node_torque', 'reaction'):
            scale = np.zeros_like(scale)
            for indices in EDGES.T:
                scale[:, indices] += .5 * np.abs(expected.edge_torque.astype(np.float64))
        error = np.abs(got.astype(np.float64) - want)
        ratio = error / (16 * np.finfo(np.float32).eps * (scale + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, got[worst], want[worst])


@pytest.mark.simulator
@pytest.mark.parametrize(('case', 'count'), CASES)
def test_nki(case, count):
    from neuron_sim.cable.core.cable_bend_twist import kernel as cable

    args = frame(case, count)
    compare(cable.run(*args), kernel_reference.run(*args))


@pytest.mark.compiled
@pytest.mark.parametrize(('case', 'count'), CASES)
def test_trn2(case, count, tmp_path):
    from neuron_sim.cable.core.cable_bend_twist import kernel as cable

    compiler = compiled.fresh()
    args = frame(case, count)
    position, edges, *dynamic = args
    kernel = cable.build(position.shape[1], edges)
    expected = kernel_reference.run(*args)
    chunks = []
    for start in range(0, count, 128):
        rows = np.arange(start, start + 128)
        rows[rows >= count] = 0
        inputs = [np.ascontiguousarray(field[rows], dtype=dtype).reshape(shape)
                  for field, dtype, shape in zip((position, *dynamic), kernel.dtypes, kernel.shapes, strict=True)]
        folder = tmp_path / str(start)
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert outputs[0].dtype == np.int32
        assert np.isin(outputs[0], [0, 1]).all()
        chunks.append(outputs)
    actual = []
    for parts, want in zip(zip(*chunks, strict=True), expected, strict=True):
        values = np.concatenate(parts)[:count].reshape(want.shape)
        actual.append(values.astype(bool) if want.dtype == bool else values)
    compare(actual, expected)
