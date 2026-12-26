"""Exact affine and edge checks for the standalone tetrahedron kernel.

Check successive tetrahedron poses in the trn2 compiler simulator.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.fem.core.fem_tet_deformation import run as numpy_ref
from tests.support import compiled

KERNEL_REST = np.array([[1, -2, 3], [3, -2, 3], [2, 0, 3], [0, -1, 4], [2, -3, 1]], np.float32)
KERNEL_TETS = np.array([[0, 1, 2, 3], [2, 0, 1, 4]], np.int32)


def _check(result, reference, tets, current):
    for actual, expected in zip(result, numpy_ref(reference, tets, current), strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
    gradient, volume, ratio = result
    assert (volume > 0).all()
    for index, nodes in enumerate(tets):
        base, *others = nodes
        rest = reference[others] - reference[base]
        moved = current[:, others] - current[:, base, None]
        np.testing.assert_array_equal(gradient[:, index] @ rest.T, moved.swapaxes(1, 2))
    return gradient, volume, ratio


@pytest.mark.simulator
@pytest.mark.parametrize("matrix, offset, determinant", [
    pytest.param(np.eye(3), 0, 1, id="identity"),
    pytest.param(np.eye(3), [5, 7, -11], 1, id="translation"),
    pytest.param([[0, -1, 0], [1, 0, 0], [0, 0, 1]], 0, 1, id="rotation"),
    pytest.param(np.diag([2, 0.5, 4]), 0, 4, id="stretch"),
    pytest.param([[1, 0.5, -1], [0, 1, 0.25], [0, 0, 1]], [-3, 2, 1], 1, id="shear"),
    pytest.param(np.diag([1, 2, 0]), 0, 0, id="flat"),
    pytest.param(np.zeros((3, 3)), [2, -1, 3], 0, id="collapsed"),
    pytest.param(np.diag([1, -2, 4]), 0, -8, id="inverted"),
])
def test_affine(matrix, offset, determinant):
    from neuron_sim.fem.core import fem_deformation_gradient as fem
    from tests.support.kernel_contract_checks import simulator_only

    current = (KERNEL_REST @ np.asarray(matrix).T + offset).astype(np.float32)[None]
    with simulator_only():
        result = fem.run(KERNEL_REST, KERNEL_TETS, current)
    gradient, volume, ratio = _check(result, KERNEL_REST, KERNEL_TETS, current)
    np.testing.assert_array_equal(gradient, np.broadcast_to(matrix, gradient.shape))
    np.testing.assert_array_equal(volume, np.array([4, 8], np.float32) / 6)
    np.testing.assert_array_equal(ratio, np.full(ratio.shape, determinant))


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_rotations(nenv):
    from neuron_sim.fem.core import fem_deformation_gradient as fem
    from tests.support.kernel_contract_checks import simulator_only

    rng = np.random.default_rng(1031)
    rotations = np.empty((nenv, 3, 3))
    for matrix, quat in zip(rotations, rng.normal(size=(nenv, 4)), strict=True):
        mujoco.mju_quat2Mat(matrix.ravel(), quat / np.linalg.norm(quat))
    reference = np.array([[0, 0, 0], [0, 0, 2], [0.5, 0, 0], [0, 4, 0]], np.float32)
    current = (reference @ rotations.swapaxes(1, 2)).astype(np.float32)
    with simulator_only():
        result = fem.run(reference, KERNEL_TETS[:1], current)
    gradient, _, ratio = _check(result, reference, KERNEL_TETS[:1], current)
    np.testing.assert_array_equal(gradient[:, 0], rotations.astype(np.float32))
    assert (ratio > 0).all()


def _kernel_poses(nenv):
    current = np.tile(KERNEL_REST, (nenv, 1, 1))
    current[:, 1, 0] += np.arange(nenv, dtype=np.float32) / 64
    current[:, 4, 1] -= 0.25
    return current


@pytest.mark.simulator
def test_reorder_shared_face():
    from neuron_sim.fem.core import fem_deformation_gradient as fem
    from tests.support.kernel_contract_checks import simulator_only

    current = _kernel_poses(7)
    reordered = KERNEL_TETS[:, [3, 0, 1, 2]]
    with simulator_only():
        original = fem.run(KERNEL_REST, KERNEL_TETS, current)
        permuted = fem.run(KERNEL_REST, reordered, current)
    _check(permuted, KERNEL_REST, reordered, current)
    for actual, expected in zip(permuted, original, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.simulator
def test_nonbinary_inverse():
    from neuron_sim.fem.core import fem_deformation_gradient as fem
    from tests.support.kernel_contract_checks import simulator_only

    reference = KERNEL_REST.copy()
    reference[1, 0] = 4
    current = reference[None].copy()
    current[0, 3, 2] += 1
    with simulator_only():
        result = fem.run(reference, KERNEL_TETS, current)
    gradient, volume, ratio = _check(result, reference, KERNEL_TETS, current)
    np.testing.assert_array_equal(gradient[0], [np.diag([1, 1, 2]), np.eye(3)])
    np.testing.assert_array_equal(volume, [1, 2])
    np.testing.assert_array_equal(ratio, [[2, 1]])


@pytest.mark.simulator
@pytest.mark.parametrize("nenv, count", [(0, 2), (7, 0)])
def test_empty(nenv, count):
    from neuron_sim.fem.core import fem_deformation_gradient as fem

    current = _kernel_poses(nenv)
    program = fem.build(KERNEL_REST, KERNEL_TETS[:count])
    with patch.object(program, "simulate_batch") as launch:
        _check(program.run(current), KERNEL_REST, KERNEL_TETS[:count], current)
        launch.assert_not_called()


@pytest.mark.simulator
@pytest.mark.parametrize("group", [1, 2])
def test_runtime_nodes_and_tail(group):
    from neuron_sim.fem.core import fem_deformation_gradient as fem
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    current = _kernel_poses(129)
    changed = current.copy()
    changed[-1, 3, 2] -= 3
    with simulator_only():
        program = fem.build(KERNEL_REST, KERNEL_TETS, G=group)
        assert program.reads == ("current",)
        assert program.shapes == ((128, group, len(KERNEL_REST), 3),)
        assert 0 < program.sbuf_peak <= CAPACITY
        assert program.instructions["DMA"] == 4 and program.instructions["Vector"] > 0
        with patch.object(program, "simulate_batch", wraps=program.simulate_batch) as launch:
            before = program.run(current)
            after = program.run(changed)
            assert launch.call_count == 2 * (2 if group == 1 else 1)
    _check(before, KERNEL_REST, KERNEL_TETS, current)
    _check(after, KERNEL_REST, KERNEL_TETS, changed)
    affected = np.zeros((129, 2), bool)
    affected[-1, 0] = True
    np.testing.assert_array_equal((before[0] != after[0]).any(axis=(-2, -1)), affected)
    np.testing.assert_array_equal(before[2] != after[2], affected)


@pytest.mark.simulator
@pytest.mark.parametrize("last", [KERNEL_REST[0], KERNEL_REST[1] + KERNEL_REST[2] - KERNEL_REST[0], [0, 1, np.inf]])
def test_bad_reference(last):
    from neuron_sim.fem.core import fem_deformation_gradient as fem

    reference = KERNEL_REST.copy()
    reference[4] = last
    with np.errstate(invalid="ignore"), pytest.raises(ValueError, match="reference volume"):
        fem.run(reference, KERNEL_TETS, KERNEL_REST[None])


@pytest.mark.simulator
@pytest.mark.parametrize("index", [-1, len(KERNEL_REST)])
def test_bad_index(index):
    from neuron_sim.fem.core import fem_deformation_gradient as fem

    tets = KERNEL_TETS.copy()
    tets[0, 2] = index
    with pytest.raises(IndexError):
        fem.run(KERNEL_REST, tets, KERNEL_REST[None])


@pytest.mark.compiled
def test_compiled(tmp_path):
    from neuron_sim.fem.core import fem_deformation_gradient as fem

    current = _kernel_poses(128)
    current[0, 3] = current[0, 0]
    current[1, 3, 2] -= 2
    program = fem.build(KERNEL_REST, KERNEL_TETS)
    compile_trn2 = compiled.namespace()["compile_trn2"]
    neff, outputs = compile_trn2(program.function, current.reshape(program.shapes[0]),
                                 artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    gradient, ratio = outputs
    result = gradient.reshape(128, 2, 3, 3), program.reference_volume, ratio.reshape(128, 2)
    _check(result, KERNEL_REST, KERNEL_TETS, current)


COMPILED_REST = np.array([[1, 2, -1], [3, 2, -1], [2, 4, -1], [2, 3, 0], [0, 3, -3]], np.float32)
COMPILED_TETS = np.array([[0, 1, 2, 3], [2, 0, 1, 4]], np.int32)


def _compiled_poses(nenv, node):
    rest = np.tile(COMPILED_REST, (nenv, 1, 1))
    translated = rest + np.array([3, -5, 2], np.float32)
    shear = np.tile(np.eye(3, dtype=np.float32), (nenv, 1, 1))
    shear[:, 0, 1] = (np.arange(nenv, dtype=np.float32) + 1) / 128
    shear[:, 0, 2] = -.5
    shear[:, 1, 2] = .25
    sheared = translated @ shear.swapaxes(1, 2)
    perturbed = sheared.copy()
    perturbed[:, node] += shear[:, 0, 1, None] * np.array([.25, -.5, .75], np.float32)
    return dict(translate=translated, shear=sheared, perturb=perturbed, restore=rest)


def _compiled(program, current, compiler, folder):
    data = SimpleNamespace(nenv=len(current), current=current)
    batches = program.batches(data)
    gradients, ratios = [], []
    for start, args in zip(range(0, data.nenv, 128), batches, strict=True):
        artifacts = folder / f"batch-{start // 128}"
        artifacts.mkdir(parents=True)
        neff, outputs = compiler(program.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        gradient, ratio = outputs
        assert gradient.shape == (128, 1, 2, 9)
        assert ratio.shape == (128, 1, 2, 1)
        count = min(128, data.nenv - start)
        gradients.append(gradient[:count].reshape(count, 2, 3, 3))
        ratios.append(ratio[:count].reshape(count, 2))
    return np.concatenate(gradients), np.concatenate(ratios)


@pytest.mark.compiled
@pytest.mark.parametrize("order", [[0, 1], [1, 0]], ids=["original", "swapped"])
@pytest.mark.parametrize("nenv,node", [(1, 3), (7, 4), (7, 0), (129, 2)])
def test_compiled_sequence(monkeypatch, tmp_path, order, nenv, node):
    from neuron_sim.fem.core import fem_deformation_gradient as fem

    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    compiler = compiled.namespace()["compile_trn2"]
    program = fem.build(COMPILED_REST.copy(), COMPILED_TETS[order], G=1)
    physical = np.argsort(order)
    reference_edges = COMPILED_REST[COMPILED_TETS[:, 1:]] - COMPILED_REST[COMPILED_TETS[:, :1]]
    for step, current in _compiled_poses(nenv, node).items():
        gradient, ratio = _compiled(program, current, compiler, tmp_path / step)
        gradient = gradient[:, physical]
        result = gradient, program.reference_volume[physical], ratio[:, physical]
        for actual, expected in zip(result, numpy_ref(COMPILED_REST, COMPILED_TETS, current), strict=True):
            np.testing.assert_array_equal(actual, expected, strict=True, err_msg=step)
        moved = current[:, COMPILED_TETS[:, 1:]] - current[:, COMPILED_TETS[:, :1]]
        mapped = gradient @ reference_edges.swapaxes(-1, -2)
        np.testing.assert_array_equal(mapped, moved.swapaxes(-1, -2), strict=True, err_msg=step)
        if nenv == 129 and step in ("shear", "perturb"):
            assert (gradient[128] != gradient[0]).any(axis=(1, 2)).all()
            if step == "perturb":
                assert (ratio[128] != ratio[0]).all()
