"""Closed forms and complex-step energy gradients with frozen material frames.

Compare both NKI execution paths to the float32 two-axis bending assembly.
"""

from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cable.core.cable_anisotropic_bending.reference import assemble
from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize
from tests.support import compiled

REFERENCE_EDGES = np.array([[0, 1], [1, 2]])
CORNER = np.array([[0, 0, 0], [2, 0, 0], [2, 4, 0]])
AXES = np.eye(3)[:2]

KERNEL_EDGES = np.array([[2, 3], [0, 1], [4, 5], [1, 2], [3, 4]])
CHAIN = np.array([[0, 0, 0], [2, 0, 0], [2, 4, 0], [3, 5, 2], [5, 4, 3], [6, 2, 2]], np.float32)
CASES = ('first', 'second', 'zero', 'isotropic', 'reverse_frame', 'swap', 'scaled', 'natural',
         'straight', 'rotated', 'mixed', 'zero_edge', 'fold', 'zero_axis', 'collinear', 'near_fold')


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(name, actual, expected, dtype, scale=None):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.dtype == dtype and actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    bound = (16 if dtype == np.float32 else 128) * float(np.finfo(dtype).eps) * (1 + scale)
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1, (name, ratio)


@pytest.mark.parametrize('stiffness', [(2, 5), (5, 2), (0, 4), (3, 0), (0, 0)])
def test_principal_stiffness(dtype, stiffness):
    result = assemble(CORNER[None].astype(dtype), REFERENCE_EDGES, AXES, stiffness, [-0.5, -0.25])
    first, second = stiffness
    start = [0, -1.25 * second / 2, 0]
    end = [0.5 * first / 4, 0, 0]
    middle = -np.add(start, end)
    np.testing.assert_array_equal(result.hinge_valid, [[False, True, False]])
    check('curvature', result.curvature, [[[0, 0], [-1, 1], [0, 0]]], dtype)
    check('energy', result.energy, [[0, (0.25 * first + 1.5625 * second) / 2, 0]], dtype)
    check('node_force', result.node_force, [[start, middle, end]], dtype)
    for field, force in zip(result[2:5], (start, middle, end), strict=True):
        np.testing.assert_array_equal(field, [[[0, 0, 0], force, [0, 0, 0]]])


def test_exchange_axes(dtype):
    position = CORNER[None].astype(dtype)
    original = assemble(position, REFERENCE_EDGES, AXES, [1, 4], [-0.25, 0.5])
    exchanged = assemble(position, REFERENCE_EDGES, AXES[::-1], [4, 1], [0.5, -0.25])
    np.testing.assert_array_equal(exchanged.curvature, original.curvature[..., ::-1])
    for actual, expected in zip(exchanged[1:], original[1:], strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize('angle', [0, 0.37, -1.2])
def test_isotropic_limit(dtype, angle):
    cosine, sine = np.cos(angle), np.sin(angle)
    frame = np.array([[cosine, sine], [-sine, cosine]]) @ [[-np.sqrt(0.5), np.sqrt(0.5), 0], [0, 0, 1]]
    result = assemble(CORNER[None].astype(dtype), REFERENCE_EDGES, frame, 2)
    check('energy', result.energy, [[0, 2, 0]], dtype)
    check('node_force', result.node_force, [[[0, -1, 0], [-0.5, 1, 0], [0.5, 0, 0]]], dtype)


def test_natural_bend(dtype):
    result = assemble(CORNER[None].astype(dtype), REFERENCE_EDGES, AXES, [3, 7], [-1, 1])
    np.testing.assert_array_equal(result.curvature[0, 1], [-1, 1])
    assert result.hinge_valid[0, 1]
    for field in result[1:-1]:
        np.testing.assert_array_equal(field, 0)


def test_straight_with_preferred_bend(dtype):
    position = np.array([[[0, 0, 0], [2, 0, 0], [3, 0, 0]]], dtype=dtype)
    result = assemble(position, REFERENCE_EDGES, np.eye(3)[1:], [2, 4], [0.5, -0.5])
    np.testing.assert_array_equal(result.curvature, 0)
    check('energy', result.energy, [[0, 0.75, 0]], dtype)
    check('node_force', result.node_force, [[[0, 0.5, -1], [0, -1.5, 3], [0, 1, -2]]], dtype)


def test_degenerate_batch(dtype):
    position = np.tile(CORNER.astype(dtype), (6, 1, 1))
    position[0, 0] = position[0, 1]
    position[1, 2] = position[1, 1]
    position[2, 2] = position[2, 0]
    frame = np.tile(AXES.astype(dtype), (6, 1, 1, 1))
    frame[3, 0, 0] = 0
    frame[4, 0, 1] = -frame[4, 0, 0]
    with np.errstate(all='raise'):
        result = assemble(position, REFERENCE_EDGES, frame, [1, 2], [1, -1])
    valid = np.zeros((6, 3), dtype=bool)
    valid[-1, 1] = True
    np.testing.assert_array_equal(result.hinge_valid, valid, strict=True)
    for field in result[:-1]:
        np.testing.assert_array_equal(field[:-1], 0)
    assert result.energy[-1, 1] == 6


def test_disconnected_coincident_nodes(dtype):
    position = CORNER[None, [0, 1, 1, 2]].astype(dtype)
    result = assemble(position, np.array([[0, 1], [2, 3]]), AXES, 2, 1)
    for field in result:
        np.testing.assert_array_equal(field, 0)


def test_break_preserves_neighbor_load(dtype):
    position = CORNER[None, [0, 1, 2, 2, 0]].astype(dtype)
    edges = np.array([[2, 3], [0, 1], [3, 4], [1, 2]])
    result = assemble(position, edges, AXES, [2, 4], [-0.5, -0.25])
    np.testing.assert_array_equal(result.hinge_valid, [[False, True, False, False, False]])
    np.testing.assert_array_equal(result.energy, [[0, 3.375, 0, 0, 0]])
    np.testing.assert_array_equal(result.node_force, [[[0, -2.5, 0], [-0.25, 2.5, 0], [0.25, 0, 0],
                                                       [0, 0, 0], [0, 0, 0]]])


def hinge_reference(points, frame, stiffness, rest):
    axes = frame / np.linalg.norm(frame, axis=-1, keepdims=True)

    def evaluate(triple):
        segments = np.diff(triple, axis=1)
        lengths = np.sqrt(np.einsum('ebi,ebi->eb', segments, segments))
        components = np.einsum('ebi,eai->eba', segments, axes) / lengths[..., None]
        curvature = components[:, 1] - components[:, 0]
        energy = np.sum(stiffness * (curvature - rest)**2, axis=1) / 2
        return curvature, energy

    force = np.empty_like(points)
    for node, component in np.ndindex(3, 3):
        perturbed = points.astype(complex)
        perturbed[:, node, component] += 1e-20j
        force[:, node, component] = -evaluate(perturbed)[1].imag / 1e-20
    return *evaluate(points), force


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shuffled_chain_gradient(dtype, nenv):
    rng = np.random.default_rng(18018)
    edges = np.array([[4, 1], [0, 3], [1, 0], [2, 4]])
    base = [[2, 1, 1], [1, 1, 0], [0, 0, 0], [2, 0, 2], [1, 0, 0]]
    position = (base + rng.uniform(-0.15, 0.15, (nenv, 5, 3))).astype(dtype)
    frame = np.linalg.qr(rng.normal(size=(nenv, 5, 3, 3)))[0][..., :2, :].astype(dtype)
    stiffness = rng.uniform(0.1, 3, (nenv, 5, 2)).astype(dtype)
    rest = rng.uniform(-0.5, 0.5, (nenv, 5, 2)).astype(dtype)
    result = assemble(position, edges, frame, stiffness, rest)
    valid = np.zeros((nenv, 5), dtype=bool)
    curvature = np.zeros((nenv, 5, 2))
    energy = np.zeros((nenv, 5))
    local = np.zeros((nenv, 5, 3, 3))
    terms = np.zeros((nenv, 5, 3, 3))
    for triple in ([2, 4, 1], [4, 1, 0], [1, 0, 3]):
        hinge = triple[1]
        valid[:, hinge] = True
        curvature[:, hinge], energy[:, hinge], local[:, hinge] = hinge_reference(
            position[:, triple].astype(float), frame[:, hinge].astype(float),
            stiffness[:, hinge].astype(float), rest[:, hinge].astype(float))
        for slot, node in enumerate(triple):
            terms[:, node, slot] = local[:, hinge, slot]
    np.testing.assert_array_equal(result.hinge_valid, valid, strict=True)
    check('curvature', result.curvature, curvature, dtype)
    check('energy', result.energy, energy, dtype)
    for slot, name in enumerate(('force_start', 'force_middle', 'force_end')):
        scale = np.abs(local[:, :, [0, 2]]).sum(axis=2) if slot == 1 else None
        check(name, getattr(result, name), local[:, :, slot], dtype, scale)
    check('node_force', result.node_force, terms.sum(axis=2), dtype, np.abs(terms).sum(axis=2))


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.cable.core.cable_anisotropic_bending import kernel as bending

    return bending.build(len(CHAIN), KERNEL_EDGES)


@pytest.fixture(scope='module')
def compiler():
    return compiled.fresh()


def inputs(case, count=None):
    if count is None:
        count = 1 if case == 'first' else 7 if case in CASES[:8] else 129
    shape = (count, len(CHAIN))
    position = np.tile(CHAIN, (count, 1, 1))
    frame = np.tile(np.eye(3, dtype=np.float32)[:2], (*shape, 1, 1))
    stiffness = np.tile(np.array([.75, 2], np.float32), (*shape, 1))
    rest = np.tile(np.array([-.5, .25], np.float32), (*shape, 1))
    if case in ('first', 'second', 'zero', 'isotropic'):
        stiffness[:] = {'first': [3, 0], 'second': [0, 3], 'zero': [0, 0], 'isotropic': [1, 1]}[case]
    elif case == 'reverse_frame':
        frame[1::2, :, 0] *= -1
    elif case == 'swap':
        frame[:, 1::2] = frame[:, 1::2, ::-1].copy()
    elif case == 'scaled':
        frame *= np.array([[2.**60], [2.**-60]], np.float32)
    elif case == 'natural':
        rest[:, 1] = [-1, 1]
    elif case == 'rotated':
        angle = np.linspace(-2, 2, count, dtype=np.float32)
        frame[:, :, 0, 0] = frame[:, :, 1, 1] = np.cos(angle)[:, None]
        frame[:, :, 0, 1] = np.sin(angle)[:, None]
        frame[:, :, 1, 0] = -np.sin(angle)[:, None]
    elif case == 'mixed':
        rng = np.random.default_rng(118)
        position += rng.uniform(-.25, .25, position.shape).astype(np.float32)
        frame[:] = np.linalg.qr(rng.normal(size=(*shape, 3, 3)))[0][..., :2, :]
        rest[:] = rng.uniform(-.5, .5, rest.shape)
        stiffness[:] = rng.uniform(0, 2, stiffness.shape)
    elif case == 'straight':
        position[-1, 2] = [4, 0, 0]
    elif case == 'zero_edge':
        position[-1, 2] = position[-1, 1]
    elif case == 'fold':
        position[-1, 2] = position[-1, 0]
    elif case == 'near_fold':
        position[-1, 2] = [0, 10 * np.finfo(np.float32).eps, 0]
    elif case == 'zero_axis':
        frame[-1, 2, 1] = 0
    elif case == 'collinear':
        frame[-1, 2, 1] = -frame[-1, 2, 0]
    return SimpleNamespace(nenv=count, position=position, frame=frame, stiffness=stiffness, rest_curvature=rest)


def threshold_points(data, edges):
    start, end = edges.T
    nodes = np.intersect1d(start, end)
    if not nodes.size:
        return 0
    before = np.zeros_like(data.position)
    after = np.zeros_like(data.position)
    _, tangent = _normalize(data.position[:, end] - data.position[:, start])
    before[:, end] = after[:, start] = tangent
    _, axes = _normalize(data.frame[:, nodes])
    eps = np.finfo(np.float32).eps

    def near(left, right):
        sine = np.hypot.reduce(np.cross(left, right), axis=-1)
        return np.abs(sine - 4 * eps) < 16 * eps * (1 + 4 * eps)

    points = near(before[:, nodes], after[:, nodes]) | near(axes[..., 0, :], axes[..., 1, :])
    assert np.count_nonzero(points) <= .01 * points.size
    return np.count_nonzero(points)


def compare(kernel, data, execute, edges=KERNEL_EDGES):
    expected = assemble(data.position, edges, data.frame, data.stiffness, data.rest_curvature)
    threshold_points(data, edges)
    assert kernel.writes == expected._fields
    start, end = edges.T
    scale = np.abs(expected.force_middle.astype(float))
    scale[:, start] += np.abs(expected.force_start[:, end].astype(float))
    scale[:, end] += np.abs(expected.force_end[:, start].astype(float))
    scales = {'node_force': scale, 'force_middle': np.abs(expected.force_start.astype(float))
              + np.abs(expected.force_end.astype(float))}
    batches = [execute(*args) for args in kernel.batches(data)]
    assert len(batches) == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    for name, want, parts in zip(kernel.writes, expected, zip(*batches, strict=True), strict=True):
        for part in parts:
            assert part.shape == (128, kernel.G, want.shape[1], want.shape[2] if want.ndim == 3 else 1)
            assert part.dtype == (np.int32 if name == 'hinge_valid' else np.float32)
        actual = np.concatenate(parts).reshape(-1, *want.shape[1:])[:data.nenv]
        if name == 'hinge_valid':
            np.testing.assert_array_equal(actual, want)
            continue
        assert np.isfinite(actual).all()
        if name != 'node_force':
            np.testing.assert_array_equal(actual[~expected.hinge_valid], 0)
            if name != 'curvature':
                np.testing.assert_array_equal(actual[expected.energy == 0], 0)
        else:
            np.testing.assert_array_equal(actual[scale == 0], 0)
        bound = 16 * float(np.finfo(np.float32).eps) * (1 + scales.get(name, np.abs(want.astype(float))))
        error = np.abs(actual.astype(float) - want)
        ratio = error / bound
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, actual[worst], want[worst], ratio.max())


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_level1(kernel, case):
    compare(kernel, inputs(case), kernel.simulate_batch)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_level2(kernel, case, compiler, tmp_path):
    batches = count()

    def execute(*args):
        directory = tmp_path / str(next(batches))
        directory.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(directory),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert sum(compiler.instruction_counts(directory).values()) > 0
        return outputs

    compare(kernel, inputs(case), execute)


@pytest.mark.simulator
@pytest.mark.parametrize('edges', [np.empty((0, 2), int), KERNEL_EDGES[:3], KERNEL_EDGES[:, ::-1],
                                   np.array([[4, 0], [3, 5], [0, 2], [5, 1]])])
def test_level1_topology(edges):
    from neuron_sim.cable.core.cable_anisotropic_bending import kernel as bending

    kernel = bending.build(len(CHAIN), edges, G=2)
    compare(kernel, inputs('mixed'), kernel.simulate_batch, edges)


@pytest.mark.simulator
def test_level1_broadcast():
    from neuron_sim.cable.core.cable_anisotropic_bending import kernel as bending

    position = CHAIN[None, :3]
    edges = np.array([[0, 1], [1, 2]])
    result = bending.run(position, edges, np.eye(3)[:2], [2, 4])
    np.testing.assert_array_equal(result.hinge_valid, [[False, True, False]], strict=True)
    np.testing.assert_array_equal(result.curvature[0, 1], [-1, 1])
    np.testing.assert_array_equal(result.energy, [[0, 3, 0]])
    np.testing.assert_array_equal(result.node_force[0], [[0, -2, 0], [-.5, 2, 0], [.5, 0, 0]])
