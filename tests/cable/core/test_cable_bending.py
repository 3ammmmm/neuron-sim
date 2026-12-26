"""Closed forms and independent energy differences for cable hinges, then the kernel against the reference.

The kernel cases cover local hinge loads and ordered assembly on a shuffled chain.
The compiled cases execute the lowered trn2 instructions for every physical batch.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.cable.core.cable_bending import reference as numpy_ref
from neuron_sim.cable.core.cable_bending.reference import run
from tests.support.mujoco_reference import metrics

RULE = json.loads((metrics.assets_dir() / 'tolerances.json').read_text())['segments']['passive']['*']['qfrc_spring']
REFERENCE_EDGES = np.array([[0, 1], [1, 2]])
REFERENCE_STRAIGHT = np.array([[0, 0, 0], [1, 0, 0], [3, 0, 0]])
REFERENCE_CORNER = np.array([[0, 0, 0], [2, 0, 0], [2, 4, 0]])


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_check(actual, expected, dtype):
    assert actual.dtype == dtype
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    error = np.abs(actual - expected) / (np.abs(expected) + RULE['floor'])
    assert error.max() <= RULE[np.dtype(dtype).name]


def test_unequal_corner(dtype):
    result = run(REFERENCE_CORNER[None].astype(dtype), REFERENCE_EDGES, REFERENCE_STRAIGHT, 2)
    reference_check(result.energy, [[0, 2, 0]], dtype)
    forces = np.array([[0, -1, 0], [-0.5, 1, 0], [0.5, 0, 0]])
    for field, force in zip(result[1:4], forces, strict=True):
        reference_check(field, [[np.zeros(3), force, np.zeros(3)]], dtype)
    reference_check(result.node_force, forces[None], dtype)
    np.testing.assert_array_equal(result.hinge_valid, [[False, True, False]])


@pytest.mark.parametrize('current,rest,stiffness', [
    (REFERENCE_STRAIGHT, REFERENCE_STRAIGHT, 3), (REFERENCE_CORNER, REFERENCE_CORNER, 3),
    (REFERENCE_CORNER, REFERENCE_STRAIGHT, 0),
    ([[0, 0, 0], [5, 0, 0], [9, 0, 0]], REFERENCE_STRAIGHT, 2),
    ([[0, 0, 0], [5, 0, 0], [5, 1, 0]], REFERENCE_CORNER, 2),
])
def test_no_response(dtype, current, rest, stiffness):
    result = run(np.array([current], dtype=dtype), REFERENCE_EDGES, rest, stiffness)
    np.testing.assert_array_equal(result.hinge_valid, [[False, True, False]])
    for field in result[:-1]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('segment', [0, 1])
def test_disabled_or_collapsed(dtype, segment):
    position = np.tile(REFERENCE_CORNER.astype(dtype), (5, 1, 1))
    rest = np.tile(REFERENCE_STRAIGHT.astype(dtype), (5, 1, 1))
    edges = np.ones((5, 2), dtype=bool)
    hinges = np.ones((5, 3), dtype=bool)
    position[0, segment] = position[0, segment + 1]
    rest[1, segment] = rest[1, segment + 1]
    edges[2, segment] = False
    hinges[3, 1] = False
    with np.errstate(all='raise'):
        result = run(position, REFERENCE_EDGES, rest, 2, edges, hinges)
    valid = np.zeros_like(hinges)
    valid[4, 1] = True
    np.testing.assert_array_equal(result.hinge_valid, valid, strict=True)
    for field in result[:-1]:
        np.testing.assert_array_equal(field[:4], 0)
    reference_check(result.energy[4], [0, 2, 0], dtype)
    reference_check(result.node_force[4], [[0, -1, 0], [-0.5, 1, 0], [0.5, 0, 0]], dtype)


def test_disconnected_coincident_points(dtype):
    position = REFERENCE_CORNER[[0, 1, 1, 2]][None].astype(dtype)
    result = run(position, np.array([[0, 1], [2, 3]]), REFERENCE_STRAIGHT[[0, 1, 1, 2]], 1)
    for field in result:
        np.testing.assert_array_equal(field, 0)


def test_break_preserves_other_hinges(dtype):
    position = np.array([[0, 0, 0], [2, 0, 0], [2, 4, 0], [3, 4, 0], [3, 4, 1]], dtype=dtype)
    rest = np.zeros_like(position)
    rest[:, 0] = np.arange(5)
    edges = np.array([[2, 3], [0, 1], [3, 4], [1, 2]])
    result = run(position[None], edges, rest, 2, [False, True, True, True])
    np.testing.assert_array_equal(result.hinge_valid, [[False, True, False, False, False]])
    reference_check(result.energy, [[0, 2, 0, 0, 0]], dtype)
    reference_check(result.node_force, [[[0, -1, 0], [-0.5, 1, 0], [0.5, 0, 0], [0, 0, 0], [0, 0, 0]]], dtype)


def test_collinear_limits(dtype):
    folded = [[0, 0, 0], [2, 0, 0], [1, 0, 0]]
    with np.errstate(all='raise'):
        result = run(np.array([REFERENCE_STRAIGHT, folded], dtype=dtype), REFERENCE_EDGES, REFERENCE_CORNER, 1)
    reference_check(result.energy, [[0, 1, 0], [0, 3 - 2 * np.sqrt(2), 0]], dtype)
    for field in result[1:5]:
        np.testing.assert_array_equal(field, 0)


def curvature(points):
    first, second = np.moveaxis(np.diff(points, axis=-2), -2, 0)
    angle = np.arctan2(np.linalg.norm(np.cross(first, second), axis=-1), np.sum(first * second, axis=-1))
    return 2 * np.sin(angle / 2)


def reference(points, rest, stiffness):
    rest_curve = curvature(rest.astype(np.float64))

    def energy(sample):
        return 0.5 * stiffness.astype(np.float64) * (curvature(sample) - rest_curve) ** 2

    points = points.astype(np.float64)
    step = np.finfo(np.float64).eps ** 0.2
    forces = np.empty_like(points)
    for node, axis in np.ndindex(3, 3):
        shift = np.zeros((3, 3))
        shift[node, axis] = step
        forces[:, node, axis] = (
            energy(points + 2 * shift) - energy(points - 2 * shift)
            - 8 * (energy(points + shift) - energy(points - shift))
        ) / (12 * step)
    return energy(points), forces


def test_underbent(dtype):
    position = np.array([[[0, 0, 0], [1.2, 0, 0], [3, 0.4, 1.1]]], dtype=dtype)
    rest = REFERENCE_CORNER.astype(dtype)
    stiffness = dtype(0.7)
    result = run(position, REFERENCE_EDGES, rest, stiffness)
    energy, forces = reference(position, rest, stiffness)
    reference_check(result.energy[:, 1], energy, dtype)
    reference_check(np.stack([field[:, 1] for field in result[1:4]], axis=1), forces, dtype)
    reference_check(result.node_force, forces, dtype)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shuffled_chain(dtype, nenv):
    edges = np.array([[4, 1], [3, 0], [1, 3], [2, 4]])
    points = np.array([[4, 6, 2], [2, 3, -1], [0, 0, 0], [5, 3, 1], [2, 0, 1]], dtype=dtype)
    rest = np.array([[8, 2, 0], [4, 0, 0], [0, 0, 0], [6, 1, 0], [2, 0, 0]], dtype=dtype)
    stiffness = np.array([0, 0.32, 0, 0.15, 0.23], dtype=dtype)
    quats = np.random.default_rng(6006).standard_normal((nenv, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    rotations = np.empty((nenv, 3, 3))
    for matrix, quat in zip(rotations, quats, strict=True):
        mujoco.mju_quat2Mat(matrix.ravel(), quat)
    position = (points @ rotations).astype(dtype)
    result = run(position, edges, rest, stiffness)
    valid = np.tile([False, True, False, True, True], (nenv, 1))
    np.testing.assert_array_equal(result.hinge_valid, valid, strict=True)
    expected = np.zeros(position.shape, dtype=np.float64)
    base = np.zeros_like(points, dtype=np.float64)
    for triple in ([2, 4, 1], [4, 1, 3], [1, 3, 0]):
        middle = triple[1]
        energy, forces = reference(position[:, triple], rest[triple], stiffness[middle])
        base_energy, base_force = reference(points[None, triple], rest[triple], stiffness[middle])
        reference_check(result.energy[:, middle], energy, dtype)
        reference_check(result.energy[:, middle], np.repeat(base_energy, nenv), dtype)
        actual = np.stack([field[:, middle] for field in result[1:4]], axis=1)
        reference_check(actual, forces, dtype)
        reference_check(actual, base_force @ rotations, dtype)
        expected[:, triple] += forces
        base[triple] += base_force[0]
    for field in result[:4]:
        np.testing.assert_array_equal(field[~valid], 0)
    reference_check(result.node_force, expected, dtype)
    reference_check(result.node_force, base @ rotations, dtype)
    reference_check(result.node_force.sum(axis=1), np.zeros((nenv, 3)), dtype)
    reference_check(np.cross(position, result.node_force).sum(axis=1), np.zeros((nenv, 3)), dtype)


EDGES = np.array([[4, 1], [3, 0], [1, 3], [2, 4]])
CHAIN = [2, 4, 1, 3, 0]
TRIPLE = np.array([[0, 1], [1, 2]])
STRAIGHT = np.array([[0, 0, 0], [1, 0, 0], [3, 0, 0]], np.float32)
CORNER = np.array([[0, 0, 0], [2, 0, 0], [2, 4, 0]], np.float32)
LIMIT = 16 * np.finfo(np.float32).eps


def frames(nenv):
    random = np.random.default_rng(106)
    points = np.array([[4, 6, 2], [2, 3, -1], [0, 0, 0], [5, 3, 1], [2, 0, 1]])
    rotation, _ = np.linalg.qr(random.normal(size=(nenv, 3, 3)))
    position = (points @ rotation).astype(np.float32)
    rest = np.tile(np.array([[8, 2, 0], [4, 0, 0], [0, 0, 0], [6, 1, 0], [2, 0, 0]], np.float32), (nenv, 1, 1))
    stiffness = random.uniform(0.1, 1, (nenv, 5)).astype(np.float32)
    edges = np.ones((nenv, 4), bool)
    hinges = np.ones((nenv, 5), bool)
    if nenv >= 7:
        position[0, CHAIN] = [[0, 0, 0], [2, 0, 0], [2, 4, 0], [3, 4, 0], [3, 4, 1]]
        rest[0, CHAIN, 1] = 0
        stiffness[0] = 2
        position[1] = rest[0]
        position[2, 4] = position[2, 1]
        rest[3, 3] = rest[3, 1]
        edges[4, 2] = False
        hinges[5, 1] = False
    if nenv > 128:
        position[7, 2, 0] = np.nan
        position[8, 0, 1] = np.inf
        stiffness[9] = 0
        position[10] = rest[10]
        position[11] = rest[0]
        position[11, 0, 0] = 3
        stiffness[12, 1] = 0
        rest[13, 2, 0] = np.nan
        edges[14, 3] = False
        position[14, 2] = np.nan
    yield SimpleNamespace(nenv=nenv, position=position, rest_position=rest, stiffness=stiffness,
                          edge_valid=edges, hinge_enabled=hinges)
    other = (points @ rotation.transpose(0, 2, 1)).astype(np.float32)
    edges = np.ones_like(edges)
    hinges = np.ones_like(hinges)
    edges[::3, 0] = False
    hinges[1::3] = False
    yield SimpleNamespace(nenv=nenv, position=other, rest_position=np.tile(rest[0], (nenv, 1, 1)),
                          stiffness=stiffness * 1.5, edge_valid=edges, hinge_enabled=hinges)


def inputs(data):
    return data.position, EDGES, data.rest_position, data.stiffness, data.edge_valid, data.hinge_enabled


def check(actual, expected):
    worst = (0., '', ())
    for name, result, target in zip(numpy_ref.CableBending._fields, actual, expected, strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype
        if name == 'hinge_valid':
            np.testing.assert_array_equal(result, target)
            continue
        assert result.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(result[~finite], target[~finite])
        ratio = np.zeros(result.shape, np.float64)
        reference = target[finite].astype(np.float64)
        ratio[finite] = abs(result[finite] - reference) / (abs(reference) + 1)
        index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        assert ratio[index] <= LIMIT, (name, index, result[index], target[index], ratio[index])
        worst = max(worst, (float(ratio[index]), name, index))
        if name != 'node_force':
            np.testing.assert_array_equal(result[~expected.hinge_valid], 0)
        silent = target == 0 if target.ndim == 2 else np.all(target == 0, axis=-1)
        np.testing.assert_array_equal(result[silent], 0)
    return worst


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frames(nenv, monkeypatch):
    from neuron_sim.cable.core.cable_bending import kernel as cable

    kernel = cable.build(5, EDGES)
    calls = []
    simulate = cable.nki.simulate

    def track(function):
        assert function is kernel.function
        calls.append(function)
        return simulate(function)

    monkeypatch.setattr(cable.nki, 'simulate', track)
    monkeypatch.setattr(cable, 'build', lambda nodes, edges: kernel)
    for _frame, data in enumerate(frames(nenv)):
        with np.errstate(invalid='ignore'):
            expected = numpy_ref.run(*inputs(data))
        with monkeypatch.context() as guard:
            guard.setattr(numpy_ref, 'run', lambda *args: pytest.fail('unexpected reference call'))
            actual = cable.run(*inputs(data))
        check(actual, expected)
    assert len(calls) == 2 * ((nenv + 127) // 128)


@pytest.mark.simulator
@pytest.mark.parametrize('points, rest, energy', [
    (CORNER, STRAIGHT, 2), (STRAIGHT, CORNER, 2), (CORNER, CORNER, 0),
    ([[0, 0, 0], [2, 0, 0], [1, 0, 0]], STRAIGHT, 4),
])
def test_triple(points, rest, energy):
    from neuron_sim.cable.core.cable_bending import kernel as cable

    args = np.array([points], np.float32), TRIPLE, rest, 2
    actual = cable.run(*args)
    check(actual, numpy_ref.run(*args))
    np.testing.assert_allclose(actual.energy, [[0, energy, 0]], rtol=LIMIT, atol=0)
    loads = [[0, -1, 0], [-0.5, 1, 0], [0.5, 0, 0]] if points is CORNER and energy else np.zeros((3, 3))
    np.testing.assert_allclose(actual.node_force[0], loads, rtol=LIMIT, atol=0)


@pytest.mark.simulator
@pytest.mark.parametrize('edges', [np.empty((0, 2), int), np.array([[0, 1]]), np.array([[0, 1], [2, 3]])])
def test_no_hinge(edges):
    from neuron_sim.cable.core.cable_bending import kernel as cable

    position = CORNER[None, [0, 1, 1, 2]]
    for field in cable.run(position, edges, position, 1):
        np.testing.assert_array_equal(field, 0)


@pytest.mark.simulator
@pytest.mark.parametrize('edges', [np.array([[0, 1], [0, 2]]), np.array([[0, 3]]), TRIPLE.astype(float)])
def test_bad_topology(edges):
    from neuron_sim.cable.core.cable_bending import kernel as cable

    with pytest.raises(ValueError):
        cable.build(3, edges)


@pytest.mark.simulator
def test_missing_assembly_detected(monkeypatch):
    from neuron_sim.cable.core.cable_bending import kernel as cable

    data = next(frames(7))
    monkeypatch.setattr(cable._conv, 'scatter_add_static', lambda *args: None)
    actual = cable.run(*inputs(data))
    with pytest.raises(AssertionError, match='node_force'):
        check(actual, numpy_ref.run(*inputs(data)))


@pytest.fixture(scope='module')
def compiler():
    from tests.support import compiled

    return compiled.fresh()


@pytest.fixture(scope='module', params=[1, 7, 129])
def results(request, compiler, tmp_path_factory):
    from neuron_sim.cable.core.cable_bending import kernel as cable

    nenv = request.param
    kernel = cable.build(5, EDGES)
    assert kernel.writes == numpy_ref.CableBending._fields
    assert 0 < kernel.sbuf_peak <= 212984
    output = []
    for frame, data in enumerate(frames(nenv)):
        with np.errstate(invalid='ignore'):
            expected = numpy_ref.run(*inputs(data))
        batches = []
        for batch, args in enumerate(kernel.batches(data)):
            folder = tmp_path_factory.mktemp(f'bend-{nenv}-{frame}-{batch}')
            neff, fields = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                simulate_compiled=True)
            size = Path(neff).stat().st_size
            counts = compiler.instruction_counts(folder)
            assert size > 0 and sum(counts.values()) > 0
            chunk = []
            for field, target in zip(fields, expected, strict=True):
                assert field.shape == (128, 1, 5, 3 if target.ndim == 3 else 1)
                assert field.dtype == (np.int32 if target.dtype == bool else np.float32)
                if target.dtype == bool:
                    assert np.isin(field, [0, 1]).all()
                chunk.append(field.reshape(128, *target.shape[1:]).astype(target.dtype, copy=False))
            batches.append(chunk)
        assert len(batches) == (nenv + 127) // 128
        actual = cable.CableBending(*(np.concatenate(parts)[:nenv] for parts in zip(*batches, strict=True)))
        check(actual, expected)
        output.append(actual)
    return output


@pytest.mark.compiled
def test_reconfiguration(results):
    first, second = results
    np.testing.assert_array_equal(first.hinge_valid[0, CHAIN], [0, 1, 1, 1, 0])
    np.testing.assert_array_equal(second.hinge_valid[0, CHAIN], [0, 0, 0, 1, 0])
    np.testing.assert_array_equal(second.node_force[0, CHAIN[:2]], 0)
    assert second.energy[0, 3] > 0
    if len(first.energy) > 1:
        np.testing.assert_array_equal(second.node_force[1::3], 0)
        assert second.hinge_valid[2, 1] and not first.hinge_valid[2, 1]


@pytest.mark.compiled
def test_node_identity(results):
    for result in results:
        assembled = result.force_middle.copy()
        assembled[:, CHAIN[:-2]] += result.force_start[:, CHAIN[1:-1]]
        assembled[:, CHAIN[2:]] += result.force_end[:, CHAIN[1:-1]]
        np.testing.assert_array_equal(result.node_force, assembled)


@pytest.mark.compiled
def test_local_balance(results):
    for result in results:
        np.testing.assert_array_equal(result.force_middle, -(result.force_start + result.force_end))


@pytest.mark.compiled
def test_mixed_rows(results):
    first, second = results
    if len(first.energy) == 1:
        assert not np.array_equal(first.node_force, second.node_force)
        return
    np.testing.assert_allclose(first.energy[0, CHAIN], [0, 2, 2, 2, 0], atol=0, rtol=LIMIT)
    np.testing.assert_array_equal(first.node_force[1], 0)
    np.testing.assert_array_equal(first.hinge_valid[2:6, 1], False)
    np.testing.assert_array_equal(first.hinge_valid[2:6, 4], [0, 1, 1, 1])
    if len(first.energy) > 128:
        assert np.isnan(first.node_force[8]).any()
        assert np.isfinite(second.node_force).all()
        assert np.any(first.node_force[128] != 0) and np.any(second.node_force[128] != 0)
