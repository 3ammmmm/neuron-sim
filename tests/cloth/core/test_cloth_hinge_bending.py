"""Independent projected-ray angles and energy derivatives for cloth hinges, then the kernel against the reference.

Kernel part: float32 signed hinges, including shared vertices and changing physical batches. Compiled part: each
physical batch runs through the trn2 compiler's instruction simulator.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.core.cloth_hinge_bending.reference import cloth_hinge_bending
from neuron_sim.cloth.core.cloth_hinge_bending.reference import cloth_hinge_bending as numpy_ref
from tests.support.chip_probe import resources

HINGE = np.array([[0, 1, 2, 3]])
MESH = np.array([[0.3, -0.2, 0.1], [2.1, 0.6, -0.4], [-0.5, 1.3, 0.7],
                 [1.5, -1.2, 0.9], [2.8, 1.6, 1.1], [0, 0, 0]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _close(actual, expected, *, difference=False):
    tolerance = 32 * np.finfo(actual.dtype).eps
    if difference:
        tolerance = max(tolerance, 32 * np.finfo(np.float64).eps ** (2 / 3))
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)


def _reference(points, rest, stiffness):
    start, end, left, right = np.moveaxis(points, -2, 0)
    axis = end - start
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    inward = left - start
    inward -= axis * np.sum(inward * axis, axis=-1, keepdims=True)
    target = start - right
    angle = np.arctan2(np.sum(np.cross(axis, inward) * target, axis=-1), np.sum(inward * target, axis=-1))
    delta = angle - rest
    return angle, 0.5 * stiffness * np.arctan2(np.sin(delta), np.cos(delta)) ** 2


def _check(position, hinges, rest, stiffness, active=True):
    dtype = position.dtype
    rest = np.asarray(rest, dtype=dtype)
    stiffness = np.asarray(stiffness, dtype=dtype)
    result = cloth_hinge_bending(position, hinges, rest, stiffness, active)
    points = position[:, hinges].astype(np.float64)
    shape = points.shape[:2]
    mask = np.broadcast_to(active, shape)
    np.testing.assert_array_equal(result.valid, mask)
    assert result.valid.dtype == np.bool_
    assert result.angle.shape == result.energy.shape == shape
    assert result.force.shape == points.shape and result.node_force.shape == position.shape
    assert all(value.dtype == dtype for value in result[:-1])
    selected = points[mask]
    params = [np.broadcast_to(value, shape)[mask].astype(np.float64) for value in (rest, stiffness)]
    angle, energy = _reference(selected, *params)
    _close(result.angle[mask], angle)
    _close(result.energy[mask], energy)
    for field in result[:3]:
        np.testing.assert_array_equal(field[~mask], 0)
    step = np.cbrt(np.finfo(np.float64).eps)
    perturb = step * np.eye(12).reshape(12, 1, 4, 3)
    plus = _reference(selected + perturb, *params)[1]
    minus = _reference(selected - perturb, *params)[1]
    expected = np.zeros_like(points)
    expected[mask] = ((minus - plus) / (2 * step)).T.reshape(-1, 4, 3)
    _close(result.force, expected, difference=True)
    assembled = np.zeros(position.shape)
    for row, indices in enumerate(hinges):
        for slot, node in enumerate(indices):
            assembled[:, node] += expected[:, row, slot]
    _close(result.node_force, assembled, difference=True)
    _close(result.force.sum(axis=2), 0)
    _close(np.cross(position[:, hinges], result.force).sum(axis=2), 0)
    _close(result.node_force.sum(axis=1), 0)
    _close(np.cross(position, result.node_force).sum(axis=1), 0)
    return result


def _fold(angle, dtype):
    return np.array([[[0, 0, 0], [2, 0, 0], [0.25, 2, 0], [1.5, -np.cos(angle), -np.sin(angle)]]], dtype=dtype)


@pytest.mark.parametrize('angle, rest', [(0, 0), (0.7, 0), (-0.8, 0), (0, 0.4), (0.9, 0.9),
                                         (3.02, -2.8), (-3.02, 2.8)])
def test_reference_fold(dtype, angle, rest):
    result = _check(_fold(angle, dtype), HINGE, rest, 2.5)
    _close(result.angle, angle)
    delta = (angle - rest + np.pi) % (2 * np.pi) - np.pi
    _close(result.force[0, 0, 2], [0, 0, 1.25 * delta])
    if angle == rest:
        _close(result.energy, 0)
        _close(result.force, 0)


def test_reference_pi_tie(dtype):
    position = _fold(0, dtype)
    position[0, 3, 1] = 1
    result = cloth_hinge_bending(position, HINGE)
    _close(result.angle, np.pi)
    _close(result.energy, np.pi**2 / 2)
    _close(result.force[0, 0, 2, 2], np.pi / 2)
    _close(result.force[0, 0, 3, 2], -np.pi)


def test_asymmetric_winding(dtype):
    position = MESH[None].astype(dtype)
    hinges = np.array([[0, 1, 2, 3], [1, 0, 3, 2], [0, 1, 3, 2]])
    result = _check(position, hinges, [0.21, 0.21, -0.21], 1.7)
    _close(result.angle[:, 1], result.angle[:, 0])
    _close(result.angle[:, 2], -result.angle[:, 0])
    _close(result.force[:, 1], result.force[:, 0, [1, 0, 3, 2]])
    _close(result.force[:, 2], result.force[:, 0, [0, 1, 3, 2]])


def test_mirror(dtype):
    mirror = np.array([1, -1, 1], dtype=dtype)
    position = np.stack((MESH, MESH * mirror)).astype(dtype)
    result = _check(position, HINGE, [[0.3], [-0.3]], 1.2)
    _close(result.angle[1], -result.angle[0])
    _close(result.energy[1], result.energy[0])
    _close(result.node_force[1], result.node_force[0] * mirror)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_nodes(dtype, count):
    rng = np.random.default_rng(603)
    position = (MESH + rng.normal(0, 0.08, (count, *MESH.shape))).astype(dtype)
    hinges = np.array([[0, 1, 2, 3], [1, 2, 0, 4], [3, 1, 4, 0]])
    active = np.arange(count)[:, None] % 4 != [1, 2, 3]
    result = _check(position, hinges, [0.4, -0.2, 0.3], [1.2, 0.8, 0.6], active)
    np.testing.assert_array_equal(result.node_force[:, 5], 0)


def test_translation(dtype):
    position = np.stack((MESH, MESH + [3, -2, 1])).astype(dtype)
    result = _check(position, HINGE, 0.2, 1.5)
    for field in result[:4]:
        _close(field[1], field[0])


def test_rigid_motion(dtype):
    rng = np.random.default_rng(613)
    samples = rng.normal(size=(32, 4))
    quaternion = samples / np.linalg.norm(samples, axis=1, keepdims=True)
    scalar, vector = quaternion[:, :1, None], quaternion[:, None, 1:]

    def rotate(values):
        return values + 2 * np.cross(vector, np.cross(vector, values) + scalar * values)

    base = _check(MESH[None].astype(dtype), HINGE, -0.3, 1.3)
    position = (rotate(MESH) + rng.uniform(-2, 2, (32, 1, 3))).astype(dtype)
    moved = _check(position, HINGE, -0.3, 1.3)
    _close(moved.angle, np.repeat(base.angle, 32, axis=0))
    _close(moved.energy, np.repeat(base.energy, 32, axis=0))
    _close(moved.node_force, rotate(base.node_force))


@pytest.mark.parametrize('slot', [1, 2, 3])
def test_degenerate_isolation(dtype, slot):
    position = np.tile(MESH, (2, 2, 1)).astype(dtype)
    position[0, slot] = position[0, 0]
    hinges = np.vstack((HINGE, HINGE + len(MESH)))
    with np.errstate(all='raise'):
        result = cloth_hinge_bending(position, hinges, 0.4, 2.2)
    np.testing.assert_array_equal(result.valid, [[False, True], [True, True]])
    for field in result[:3]:
        np.testing.assert_array_equal(field[0, 0], 0)
        np.testing.assert_array_equal(field[0, 1], field[1, 1])
    np.testing.assert_array_equal(result.node_force[0, :6], 0)
    reference = _check(position[1:, :6], HINGE, 0.4, 2.2)
    np.testing.assert_array_equal(result.node_force[0, 6:], reference.node_force[0])


@pytest.mark.parametrize('slot', [2, 3])
def test_collinear_threshold(dtype, slot):
    position = np.repeat(_fold(0, dtype), 3, axis=0)
    position[:, slot] = [1, 0, 0]
    position[:, slot, 1] = np.array([0, 1, 2], dtype=dtype) * np.finfo(dtype).eps * (1 if slot == 2 else -1)
    with np.errstate(all='raise'):
        result = cloth_hinge_bending(position, HINGE, -0.5)
    np.testing.assert_array_equal(result.valid[:, 0], [False, False, True])
    for field in result[:4]:
        np.testing.assert_array_equal(field[:2], 0)
    _close(result.energy[2], 0.125)
    _close(result.force[2, 0, slot, 2], 0.25 / np.finfo(dtype).eps)


def test_rounded_geometry(dtype):
    position = _fold(0, np.float64) + [0, 1, 0]
    position[0, 2] = [0.5, 1 + 2**-26, 0]
    with np.errstate(all='raise'):
        result = cloth_hinge_bending(position.astype(dtype), HINGE, 0.25)
    if dtype == np.float32:
        assert not result.valid.any()
        for field in result[:4]:
            np.testing.assert_array_equal(field, 0)
    else:
        assert result.valid.all()
        _close(result.force[0, 0, 2, 2], -(2**24))


def test_inactive_padding(dtype):
    position = MESH[None].astype(dtype)
    position[:, 5] = np.nan
    with np.errstate(all='raise'):
        result = cloth_hinge_bending(position, np.array([[0, 1, 2, 5]]), np.nan, np.nan, False)
    for field in result:
        np.testing.assert_array_equal(field, 0)


def test_empty(dtype):
    result = cloth_hinge_bending(MESH[None].astype(dtype), np.empty((0, 4), dtype=int))
    assert result.force.shape == (1, 0, 4, 3)
    np.testing.assert_array_equal(result.node_force, 0)


HINGES = np.array([[0, 1, 2, 3], [1, 2, 0, 4], [3, 1, 4, 0]])
LIMIT = 16 * np.finfo(np.float32).eps
FOLDS = [(0., 0.), (0.7, 0.), (-0.8, 0.), (0., 0.4), (0.9, 0.9),
         (3.02, -2.8), (-3.02, 2.8), (0., np.pi), (0., 123456.)]


def frames(count):
    rng = np.random.default_rng(613)
    samples = rng.normal(size=(count, 4))
    rotations = samples / np.linalg.norm(samples, axis=1, keepdims=True)
    scalar, vector = rotations[:, :1, None], rotations[:, None, 1:]
    position = MESH + 2 * np.cross(vector, np.cross(vector, MESH) + scalar * MESH)
    position = (position + rng.uniform(-2, 2, (count, 1, 3))).astype(np.float32)
    active = np.ones((count, 3), bool)
    rest = np.tile(np.array([0.4, -0.2, 0.3], np.float32), (count, 1))
    stiffness = np.array([1.2, 0.8, 0.6], np.float32)
    if count >= 7:
        for index, angle in enumerate((3.02, -3.02)):
            position[index, :4] = _fold(angle, np.float32)[0]
            rest[index, 0] = -np.sign(angle) * 2.8
        for index, slot in enumerate((1, 2, 3), 2):
            position[index, slot] = position[index, 0]
        active[5, 1] = False
        position[5, 4] = np.nan
        active[5, 2] = False
        rest[5, 1:] = [np.inf, np.nan]
        active[8::4, 0] = False
    if count > 7:
        rest[7, 0] = np.nan
        rest[8, 1] = 1e38
    yield position, HINGES, rest, stiffness, active
    moved = position.copy()
    moved[1:, 3, 2] += 0.35
    moved[-1, 1] = moved[-1, 0]
    changed = rest - 0.6
    changed[1:2] = rest[1:2]
    yield moved, HINGES, changed, stiffness, active


def check(actual, args):
    expected = numpy_ref(*args)
    np.testing.assert_array_equal(actual.valid, expected.valid)
    assert actual.valid.dtype == np.bool_
    worst = (0., '', ())
    for name in expected._fields[:-1]:
        value, reference = getattr(actual, name), getattr(expected, name)
        assert value.shape == reference.shape and value.dtype == reference.dtype == np.float32
        for predicate in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(predicate(value), predicate(reference))
        finite = np.isfinite(reference)
        ratio = np.zeros(reference.shape, np.float64)
        ref = reference[finite].astype(np.float64)
        ratio[finite] = np.abs(value[finite] - ref) / (1 + np.abs(ref))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        worst = max(worst, (float(ratio[index]), name, tuple(map(int, index))))
        if name != 'node_force':
            np.testing.assert_array_equal(value[~expected.valid], 0)
    assert worst[0] <= LIMIT, worst
    assembled = np.zeros_like(args[0])
    np.add.at(assembled, (slice(None), args[1]), actual.force)
    np.testing.assert_array_equal(actual.node_force, assembled)
    return worst


def run(*args, G=1):
    from neuron_sim.cloth.core.cloth_hinge_bending import kernel
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only():
        actual = kernel.cloth_hinge_bending(*args, G=G)
    check(actual, args)
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('angle,rest', FOLDS)
def test_kernel_fold(angle, rest):
    result = run(_fold(angle, np.float32), HINGE, rest, 2.5)
    assert abs(result.angle.item() - angle) <= LIMIT * (1 + abs(angle))
    if not angle and not rest:
        np.testing.assert_array_equal(result.force, 0)


@pytest.mark.simulator
def test_kernel_pi_tie():
    position = _fold(0., np.float32)
    position[0, 3, 1] = 1
    result = run(position, HINGE)
    assert result.angle.item() == np.float32(np.pi)
    assert result.force[0, 0, 2, 2] > 0 > result.force[0, 0, 3, 2]


@pytest.mark.simulator
@pytest.mark.parametrize('count,group', [(1, 1), (7, 1), (129, 1), (129, 2)])
def test_frames(count, group):
    from neuron_sim.cloth.core.cloth_hinge_bending import kernel

    program = kernel.build(G=group, vertices=len(MESH), hinges=HINGES)
    with patch.object(kernel, 'build', return_value=program):
        before, after = (run(*args, G=group) for args in frames(count))
    assert before.valid[-1].any() and np.any(before.node_force[-1])
    np.testing.assert_array_equal(after.node_force[-1], 0)
    assert not after.valid[-1].any()


@pytest.mark.simulator
@pytest.mark.parametrize('slot', [2, 3])
def test_threshold(slot):
    position = np.repeat(_fold(0., np.float32), 3, axis=0)
    position[:, slot] = [1, 0, 0]
    position[:, slot, 1] = np.arange(3) * np.finfo(np.float32).eps
    result = run(position, HINGE, -0.5)
    np.testing.assert_array_equal(result.valid[:, 0], [False, False, True])


@pytest.mark.simulator
def test_inactive():
    position = np.full((7, 4, 3), np.nan, np.float32)
    with np.errstate(all='raise'):
        result = run(position, HINGE, np.inf, np.nan, False)
    for field in result:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.simulator
def test_empty_and_indices():
    from neuron_sim.cloth.core.cloth_hinge_bending import kernel

    position = MESH[None].astype(np.float32)
    empty = kernel.cloth_hinge_bending(position, HINGES[:0])
    assert empty.force.shape == (1, 0, 4, 3)
    np.testing.assert_array_equal(empty.node_force, 0)
    with pytest.raises(IndexError):
        kernel.cloth_hinge_bending(position, HINGE - 1, active=False)


@pytest.mark.simulator
def test_inline():
    from neuron_sim.cloth.core.cloth_hinge_bending import kernel
    from neuron_sim.runtime.conv import Context

    cx = Context(2)
    inputs = [cx.temp(len(MESH), 3), *(cx.temp(len(HINGES), 1) for _ in range(3))]
    live = cx.live
    for output in kernel.emit(cx, *inputs, HINGES):
        cx.release(output)
    assert cx.live == live and not cx.free.intersection(tile.slot for tile in inputs)
    assert not cx.instructions['DMA']


KERNEL_MESH = MESH


def compiled(program, args, path):
    from nki import _config

    from neuron_sim.cloth.core.cloth_hinge_bending import kernel
    from tests.support import compiled as compiled_support

    position, hinges, rest, stiffness, active = args
    count = len(position)
    shape = (count, len(hinges))
    data = SimpleNamespace(nenv=count, position=position, rest_angle=np.broadcast_to(rest, shape),
                           stiffness=np.broadcast_to(stiffness, shape), active=np.broadcast_to(active, shape))
    batches = []
    for batch, inputs in enumerate(program.batches(data)):
        folder = path / str(batch)
        folder.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiled_support.compile_trn2(program.function, *inputs, artifacts_dir=str(folder),
                                                          simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = resources(folder)
        assert stats['sbuf_bytes_per_partition'] <= 212984
        assert stats['instructions']['DMA'] == program.instructions['DMA']
        batches.append(outputs)
    angle, energy, force, nodes, valid = (np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:count]
                                         for parts in zip(*batches, strict=True))
    np.testing.assert_array_equal(valid, valid.astype(bool))
    result = kernel.HingeBending(angle.reshape(shape), energy.reshape(shape), force.reshape(*shape, 4, 3),
                                 nodes, valid.reshape(shape).astype(bool))
    check(result, args)
    return result


@pytest.mark.compiled
@pytest.mark.parametrize('count', [1, 7, 129])
def test_compiled(count, tmp_path):
    from neuron_sim.cloth.core.cloth_hinge_bending import kernel

    program = kernel.build(vertices=len(KERNEL_MESH), hinges=HINGES)
    for frame, args in enumerate(frames(count)):
        result = compiled(program, args, tmp_path / f'{count}-{frame}')
        if frame:
            np.testing.assert_array_equal(result.node_force[-1], 0)


@pytest.mark.compiled
@pytest.mark.parametrize('angle,rest', FOLDS)
def test_compiled_fold(angle, rest, tmp_path):
    from neuron_sim.cloth.core.cloth_hinge_bending import kernel

    program = kernel.build(vertices=4, hinges=HINGE)
    compiled(program, (_fold(angle, np.float32), HINGE, rest, 2.5, True), tmp_path)
