"""Analytic nodal forces and independent virtual work for linear tetrahedra, then force, virtual work and
frame isolation checks on the NKI program and compiler-side checks against the float32 reference.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients
from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
from neuron_sim.fem.material.fem_element_force.reference import fem_element_force as numpy_ref
from neuron_sim.fem.material.fem_first_piola import fem_first_piola
from tests.support import compiled

_UNIT = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
_SKEW = [[1, -1, 2], [3, -1, 2], [2, 2, 2], [0, 1, 3]]
_TET = np.array([[0, 1, 2, 3]])
_PIOLA = [[1, 2, -3], [4, 0, 1], [-2, 1, 3]]


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_close(actual, expected, dtype):
    tolerance = 32 * np.finfo(dtype).eps
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)


def _analytic(reference, tets, stress):
    vertices = reference[tets].astype(np.float64)
    affine = np.concatenate((np.ones((*vertices.shape[:2], 1)), vertices), axis=-1)
    coefficients = np.linalg.solve(affine, np.broadcast_to(np.eye(4), affine.shape))
    volume = np.abs(np.linalg.det(affine)) / 6
    return -np.einsum('t,etij,tja->etai', volume, stress.astype(np.float64), coefficients[:, 1:])


def _reference_check(reference, tets, stress, valid=True):
    forces = fem_element_force(reference, tets, stress, valid)
    assert forces.shape == (*stress.shape[:2], 4, 3) and forces.dtype == stress.dtype
    mask = np.broadcast_to(valid, stress.shape[:2])
    np.testing.assert_array_equal(forces[~mask], 0)
    expected = _analytic(reference, tets, np.where(mask[..., None, None], stress, 0))
    _reference_close(forces, expected, stress.dtype)
    _reference_close(forces.sum(axis=2), 0, stress.dtype)
    return forces


def test_reference_unit_nonsymmetric(dtype):
    stress = 6 * np.array([[_PIOLA]], dtype=dtype)
    forces = _reference_check(np.array(_UNIT, dtype=dtype), _TET, stress)
    np.testing.assert_array_equal(forces[0, 0], [[0, 5, 2], [-1, -4, 2], [-2, 0, -1], [3, -1, -3]])


@pytest.mark.parametrize('mapping', [
    2 * np.eye(3), [[1, 0.5, 0], [0.5, 1, 0], [0, 0, 1]], np.diag([1, 0, -1]),
], ids=['uniform-stretch', 'pure-shear', 'collapsed-current'])
def test_upstream_virtual_work(dtype, mapping):
    reference = 2 * np.array(_SKEW, dtype=dtype)
    current = reference[None] @ np.array(mapping, dtype=dtype).T
    gradient, volume, _ = tet_gradients(reference, _TET, current)
    second = np.array([[[[2, -1, 0], [-1, 3, 1], [0, 1, 4]]]], dtype=dtype)
    stress = fem_first_piola(gradient, second, volume > 0)
    forces = _reference_check(reference, _TET, stress, volume > 0)
    virtual_gradient = np.array([[1, 2, -1], [0, -2, 3], [-1, 1, 0]], dtype=np.float64) / 4
    displacement = reference @ virtual_gradient.T + [1, -2, 0.5]
    work = np.sum(forces[0, 0] * displacement)
    reference_volume = 4 * 6 * 2 / 6
    expected = -reference_volume * np.sum((np.asarray(mapping) @ second[0, 0]) * virtual_gradient)
    _reference_close(work, expected, dtype)


def test_reference_reordered_nodes(dtype):
    reference = np.array(_SKEW, dtype=dtype)
    tets = np.array([[0, 1, 2, 3], [1, 0, 2, 3], [3, 2, 1, 0]])
    stress = np.broadcast_to(np.array(_PIOLA, dtype=dtype), (1, len(tets), 3, 3))
    forces = _reference_check(reference, tets, stress)
    _reference_close(forces[0], forces[0, 0, tets], dtype)


def test_reference_zero_and_masked_stress(dtype):
    stress = np.zeros((2, 2, 3, 3), dtype=dtype)
    stress[:, 1] = np.inf
    with np.errstate(all='raise'):
        forces = _reference_check(np.array(_UNIT, dtype=dtype), np.repeat(_TET, 2, axis=0), stress, [True, False])
    np.testing.assert_array_equal(forces, 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_batch_new_frame(dtype, nenv):
    reference = np.array(_UNIT + _SKEW, dtype=dtype)
    tets = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [0, 2, 1, 7]])
    stress = np.random.default_rng(5005).uniform(-1, 1, (nenv, 3, 3, 3)).astype(dtype)
    valid = np.indices(stress.shape[:2]).sum(axis=0) % 4 != 3
    stress[~valid] = np.nan
    before = _reference_check(reference, tets, stress, valid)
    stress[-1, 0] += np.eye(3, dtype=dtype)
    after = _reference_check(reference, tets, stress, valid)
    np.testing.assert_array_equal(after[:-1], before[:-1])
    np.testing.assert_array_equal(after[-1, 1:], before[-1, 1:])
    assert not np.array_equal(after[-1, 0], before[-1, 0])


def test_reference_rotated_coordinates(dtype):
    rng = np.random.default_rng(5005)
    rotations, _ = np.linalg.qr(rng.normal(size=(24, 3, 3)))
    rotations[:, :, 2] *= np.linalg.det(rotations)[:, None]
    reference = np.array(_SKEW, dtype=dtype) - [1, -1, 2]
    stress = np.array(_PIOLA, dtype=dtype) / 4
    base = _analytic(reference, _TET, stress[None, None])[0, 0]
    nodes = (reference @ rotations.swapaxes(-1, -2)).astype(dtype).reshape(-1, 3)
    tets = np.arange(len(nodes)).reshape(-1, 4)
    transformed = (rotations @ stress @ rotations.swapaxes(-1, -2)).astype(dtype)
    forces = _reference_check(nodes, tets, transformed[None])
    _reference_close(forces[0], base @ rotations.swapaxes(-1, -2), dtype)


@pytest.mark.parametrize('last', [[0, 1, 0], [2, 3, 0], [0, 0, np.nan]])
def test_reference_bad_reference(dtype, last):
    reference = np.array(_UNIT, dtype=dtype)
    reference[-1] = last
    with pytest.raises(ValueError, match='reference volume'):
        fem_element_force(reference, _TET, np.array([[_PIOLA]], dtype=dtype), True)


UNIT = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
SKEW = np.array([[1, -1, 2], [3, -1, 2], [2, 2, 2], [0, 1, 3]], np.float32)
TET = np.array([[0, 1, 2, 3]])
PIOLA = np.array([[1, 2, -3], [4, 0, 1], [-2, 1, 3]], np.float32)
KERNEL_REFERENCE = np.vstack((UNIT, SKEW))
KERNEL_TETS = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [0, 2, 1, 7]])


def _kernel_close(actual, expected):
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    np.testing.assert_array_equal(np.isposinf(actual), np.isposinf(expected))
    np.testing.assert_array_equal(np.isneginf(actual), np.isneginf(expected))
    finite = np.isfinite(expected)
    ratio = np.zeros(expected.shape, np.float64)
    ref = expected[finite].astype(np.float64)
    ratio[finite] = np.abs(actual[finite] - ref) / (np.abs(ref) + 1)
    assert ratio.max() <= 16 * np.finfo(np.float32).eps, (ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))


def _kernel_check(actual, reference, tets, stress, valid):
    expected = numpy_ref(reference, tets, stress, valid)
    assert actual.shape == expected.shape and actual.dtype == np.float32
    np.testing.assert_array_equal(actual[~np.broadcast_to(valid, stress.shape[:2])], 0)
    _kernel_close(actual, expected)


@pytest.mark.simulator
def test_kernel_unit_nonsymmetric():
    from neuron_sim.fem.material.fem_element_force import kernel as fem

    stress = 6 * PIOLA[None, None]
    forces = fem.fem_element_force(UNIT, TET, stress, True)
    _kernel_check(forces, UNIT, TET, stress, True)
    np.testing.assert_array_equal(forces[0, 0], [[0, 5, 2], [-1, -4, 2], [-2, 0, -1], [3, -1, -3]])


@pytest.mark.simulator
@pytest.mark.parametrize('mapping', [
    2 * np.eye(3), [[1, 0.5, 0], [0.5, 1, 0], [0, 0, 1]], np.diag([1, 0, -1]),
], ids=['stretch', 'shear', 'collapsed'])
def test_virtual_work(mapping):
    from neuron_sim.fem.material.fem_element_force import kernel as fem

    reference = 2 * SKEW
    current = reference[None] @ np.array(mapping, np.float32).T
    gradient, volume, _ = tet_gradients(reference, TET, current)
    second = np.array([[[[2, -1, 0], [-1, 3, 1], [0, 1, 4]]]], np.float32)
    stress = fem_first_piola(gradient, second, volume > 0)
    forces = fem.fem_element_force(reference, TET, stress, volume > 0)
    _kernel_check(forces, reference, TET, stress, volume > 0)
    virtual = np.array([[1, 2, -1], [0, -2, 3], [-1, 1, 0]]) / 4
    displacement = reference @ virtual.T + [1, -2, 0.5]
    work = np.sum(forces[0, 0] * displacement)
    expected = -8 * np.sum((np.asarray(mapping) @ second[0, 0]) * virtual)
    _kernel_close(work, expected)


@pytest.mark.simulator
def test_kernel_reordered_nodes():
    from neuron_sim.fem.material.fem_element_force import kernel as fem

    tets = np.array([[0, 1, 2, 3], [1, 0, 2, 3], [3, 2, 1, 0]])
    stress = np.broadcast_to(PIOLA, (1, 3, 3, 3))
    forces = fem.fem_element_force(SKEW, tets, stress, True)
    _kernel_check(forces, SKEW, tets, stress, True)
    _kernel_close(forces[0], forces[0, 0, tets])


@pytest.mark.simulator
def test_kernel_zero_and_masked_stress():
    from neuron_sim.fem.material.fem_element_force import kernel as fem

    stress = np.zeros((7, 3, 3, 3), np.float32)
    stress[:, 1] = np.inf
    stress[:, 2] = np.nan
    valid = [True, False, False]
    with np.errstate(all='raise'):
        forces = fem.fem_element_force(KERNEL_REFERENCE, KERNEL_TETS, stress, valid)
        _kernel_check(forces, KERNEL_REFERENCE, KERNEL_TETS, stress, valid)
    np.testing.assert_array_equal(forces, 0)


@pytest.mark.simulator
def test_nonfinite_valid_slots():
    from neuron_sim.fem.material.fem_element_force import kernel as fem

    stress = np.broadcast_to(PIOLA, (7, 3, 3, 3)).copy()
    stress[2, 0, 1, 0] = np.nan
    stress[6, 1, 2, 1] = -np.inf
    with np.errstate(invalid='ignore'):
        forces = fem.fem_element_force(KERNEL_REFERENCE, KERNEL_TETS, stress, True)
        _kernel_check(forces, KERNEL_REFERENCE, KERNEL_TETS, stress, True)


def _kernel_frame(nenv):
    stress = np.random.default_rng(5005).uniform(-1, 1, (nenv, 3, 3, 3)).astype(np.float32)
    valid = np.indices(stress.shape[:2]).sum(axis=0) % 4 != 3
    stress[~valid] = np.nan
    return stress, valid


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 1), (129, 1), (129, 2), (4096, 1)])
def test_new_frame(nenv, group):
    from neuron_sim.fem.material.fem_element_force import kernel as fem

    stress, valid = _kernel_frame(nenv)
    if not valid[-1, 0]:
        valid[-1, 0] = True
        stress[-1, 0] = PIOLA
    program = fem.build(KERNEL_REFERENCE, KERNEL_TETS, G=group)
    assert program.reads == ('first_piola', 'valid') and program.writes == ('forces',)
    with patch.object(program, 'simulate_batch', wraps=program.simulate_batch) as launch:
        before = program.run(stress, valid)
        _kernel_check(before, KERNEL_REFERENCE, KERNEL_TETS, stress, valid)
        stress[-1, 0] += np.eye(3, dtype=np.float32)
        after = program.run(stress, valid)
        _kernel_check(after, KERNEL_REFERENCE, KERNEL_TETS, stress, valid)
        assert launch.call_count == 2 * (1 + (nenv - 1) // (128 * group))
    np.testing.assert_array_equal(after[:-1], before[:-1])
    np.testing.assert_array_equal(after[-1, 1:], before[-1, 1:])
    delta = np.vstack((np.ones(3), -np.eye(3))) / 6
    _kernel_close(after[-1, 0] - before[-1, 0], delta)
    np.testing.assert_array_equal(after[-1, 0] != before[-1, 0], delta != 0)


@pytest.mark.simulator
def test_runtime_validity():
    from neuron_sim.fem.material.fem_element_force import kernel as fem

    program = fem.build(KERNEL_REFERENCE, KERNEL_TETS)
    stress = np.broadcast_to(PIOLA, (7, 3, 3, 3))
    valid = np.ones((7, 3), bool)
    before = program.run(stress, valid)
    _kernel_check(before, KERNEL_REFERENCE, KERNEL_TETS, stress, valid)
    valid[-1, 1] = False
    after = program.run(stress, valid)
    _kernel_check(after, KERNEL_REFERENCE, KERNEL_TETS, stress, valid)
    np.testing.assert_array_equal(after[valid], before[valid])
    np.testing.assert_array_equal(after[-1, 1], 0)


@pytest.mark.simulator
def test_kernel_rotated_coordinates():
    from neuron_sim.fem.material.fem_element_force import kernel as fem

    rotations, _ = np.linalg.qr(np.random.default_rng(5005).normal(size=(24, 3, 3)))
    rotations[:, :, 2] *= np.linalg.det(rotations)[:, None]
    nodes = ((SKEW - SKEW[0]) @ rotations.swapaxes(-1, -2)).astype(np.float32).reshape(-1, 3)
    tets = np.arange(len(nodes)).reshape(-1, 4)
    stress = (rotations @ (PIOLA / 4) @ rotations.swapaxes(-1, -2)).astype(np.float32)[None]
    _kernel_check(fem.fem_element_force(nodes, tets, stress, True), nodes, tets, stress, True)


@pytest.mark.simulator
@pytest.mark.parametrize('last', [[0, 1, 0], [2, 3, 0], [0, 0, np.nan]])
def test_kernel_bad_reference(last):
    from neuron_sim.fem.material.fem_element_force import kernel as fem

    reference = UNIT.copy()
    reference[-1] = last
    with pytest.raises(ValueError, match='reference volume'):
        fem.build(reference, TET)


@pytest.mark.compiled
def test_compiled(tmp_path):
    from neuron_sim.fem.material.fem_element_force import kernel as fem

    stress, valid = _kernel_frame(128)
    program = fem.build(KERNEL_REFERENCE, KERNEL_TETS)
    data = SimpleNamespace(nenv=len(stress), first_piola=stress, valid=valid)
    args, = program.batches(data)
    np.testing.assert_array_equal(args[1].reshape(valid.shape), valid)
    compile_trn2 = compiled.namespace()['compile_trn2']
    neff, output = compile_trn2(program.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    _kernel_check(output.reshape(128, 3, 4, 3), KERNEL_REFERENCE, KERNEL_TETS, stress, valid)


COMPILED_REFERENCE = np.array([
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
    [3, 1, -1], [5, 1, -1], [4, 4, -1], [2, 3, 0],
], np.float32)
COMPILED_TETS = np.arange(8).reshape(2, 4)
STRESS = np.array([[2, -3, 5], [7, 1, -4], [-1, 6, 3]], np.float32)
SHEAR = np.array([[0, 3, -2], [-5, 0, 1], [4, -3, 0]], np.float32)


@pytest.fixture
def compiler(monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    return compiled.namespace()


def _compiled_frame(nenv, rows):
    scale = np.linspace(0.3, 1.7, nenv, dtype=np.float32)
    stress = scale[:, None, None, None] * np.stack((STRESS, SHEAR))[:rows]
    return SimpleNamespace(nenv=nenv, first_piola=stress, valid=np.ones((nenv, rows), bool))


def _compiled_check(actual, expected, start):
    for predicate in (np.isnan, np.isposinf, np.isneginf):
        np.testing.assert_array_equal(predicate(actual), predicate(expected))
    finite = np.isfinite(expected)
    ratio = np.zeros(expected.shape, np.float64)
    ref = expected[finite].astype(np.float64)
    ratio[finite] = np.abs(actual[finite] - ref) / (np.abs(ref) + 1)
    env, elem, node, axis = map(int, np.unravel_index(ratio.argmax(), ratio.shape))
    location = (start + env, elem, node, axis)
    assert ratio.max() <= 16 * np.finfo(np.float32).eps, (ratio.max(), location)
    return float(ratio.max()), location


def _run(compiler, kernel, data, folder):
    from neuron_sim.runtime import conv as _conv

    rows = data.valid.shape[1]
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    with np.errstate(invalid='ignore'):
        expected = numpy_ref(COMPILED_REFERENCE[:4 * rows], COMPILED_TETS[:rows], data.first_piola, data.valid)
    assert expected.dtype == np.float32
    silent = ~data.valid | np.all(data.first_piola == 0, axis=(-2, -1))
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        start = 128 * index
        span = slice(start, start + 128)
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, output = compiler['compile_trn2'](
            kernel.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True,
        )
        size = Path(neff).stat().st_size
        counts = compiler['instruction_counts'](artifacts)
        assert size > 0 and counts.get('TENSOR_TENSOR', 0) > 0
        assert output.shape == (128, 1, rows, 12) and output.dtype == np.float32
        count = len(expected[span])
        actual = output[:count].reshape(count, rows, 4, 3)
        _compiled_check(actual, expected[span], start)
        np.testing.assert_array_equal(actual[silent[span]], 0)
        np.testing.assert_array_equal(args[1][:count, 0, :, 0], data.valid[span].astype(np.int32), strict=True)
        batches.append(actual)
    assert len(batches) == (data.nenv + 127) // 128
    return np.concatenate(batches)


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_single_tet(compiler, tmp_path, nenv):
    from neuron_sim.fem.material.fem_element_force import kernel as fem

    kernel = fem.build(COMPILED_REFERENCE[:4], COMPILED_TETS[:1], G=1)
    _run(compiler, kernel, _compiled_frame(nenv, 1), tmp_path / 'single')


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_zero_and_invalid(compiler, tmp_path, nenv):
    from neuron_sim.fem.material.fem_element_force import kernel as fem

    kernel = fem.build(COMPILED_REFERENCE, COMPILED_TETS, G=1)
    data = _compiled_frame(nenv, 2)
    data.first_piola[0, 0] = 0
    data.valid[::3, 1] = False
    data.valid[1::3, 0] = False
    data.first_piola[::3, 1] = [np.nan, np.inf, -np.inf]
    if nenv > 1:
        data.first_piola[2, 0, 1, 2] = np.nan
        data.first_piola[2, 1, 0, 1] = -np.inf
    _run(compiler, kernel, data, tmp_path / 'masked')


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_heterogeneous_frames(compiler, tmp_path, nenv):
    from neuron_sim.fem.material.fem_element_force import kernel as fem

    kernel = fem.build(COMPILED_REFERENCE, COMPILED_TETS, G=1)
    data = _compiled_frame(nenv, 2)
    before = _run(compiler, kernel, data, tmp_path / 'before')
    data.first_piola[-1, 1] += STRESS + 2 * np.eye(3, dtype=np.float32)
    after = _run(compiler, kernel, data, tmp_path / 'after')
    np.testing.assert_array_equal(after[:-1], before[:-1], strict=True)
    np.testing.assert_array_equal(after[-1, 0], before[-1, 0], strict=True)
    assert np.all(after[-1, 1] != before[-1, 1])
