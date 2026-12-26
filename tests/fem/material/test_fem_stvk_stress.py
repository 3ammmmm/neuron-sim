"""Exact component and strain-energy checks for tetrahedral StVK stress, then dyadic closed-form fixtures for
the NKI StVK material response and checks of StVK material and tensor bindings in trn2 compiler simulation.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.fem.core.fem_green_strain.reference import fem_green_strain
from neuron_sim.fem.material.fem_stvk_stress.reference import fem_stvk_stress
from neuron_sim.fem.material.fem_stvk_stress.reference import fem_stvk_stress as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize('strain, expected', [
    (np.zeros((3, 3)), np.zeros((3, 3))),
    (np.eye(3) / 4, np.eye(3) * 3),
    (-np.eye(3) / 8, -np.eye(3) * 1.5),
    (np.diag([0, 0.5, 0]), np.diag([1, 4, 1])),
    ([[0, 0, -0.25], [0, 0, 0], [-0.25, 0, 0]], [[0, 0, -1.5], [0, 0, 0], [-1.5, 0, 0]]),
    ([[0.5, -0.25, 0.125], [-0.25, -0.25, 0.5], [0.125, 0.5, 1]],
     [[5.5, -1.5, 0.75], [-1.5, 1, 3], [0.75, 3, 8.5]]),
], ids=['zero', 'expansion', 'compression', 'axial', 'shear', 'mixed'])
def test_components(dtype, strain, expected):
    tensor = np.array([[strain]], dtype=dtype)
    stress = fem_stvk_stress(tensor, np.array([2], dtype), np.array([3], dtype), np.array([True]))
    assert stress.shape == tensor.shape and stress.dtype == dtype
    np.testing.assert_array_equal(stress[0, 0], expected)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_material_and_environment_isolation(dtype, nenv):
    scale = np.arange(1, nenv + 1, dtype=dtype)[:, None, None, None] / 16
    strain = np.broadcast_to(scale * np.array([[1, 1, 0], [1, 0, 0], [0, 0, 0]], dtype), (nenv, 4, 3, 3)).copy()
    valid = np.ones((nenv, 4), dtype=bool)
    valid[1::3, 1] = False
    valid[:, 3] = False
    strain[~valid] = np.inf
    lame_lambda = np.array([1, 4, 1, np.nan], dtype)
    lame_mu = np.array([2, 2, 3, np.inf], dtype)
    for values in (strain, lame_lambda, lame_mu, valid):
        values.setflags(write=False)
    with np.errstate(all='raise'):
        stress = fem_stvk_stress(strain, lame_lambda, lame_mu, valid)
    expected = scale * np.array([
        [[5, 4, 0], [4, 1, 0], [0, 0, 1]],
        [[8, 4, 0], [4, 4, 0], [0, 0, 4]],
        [[7, 6, 0], [6, 1, 0], [0, 0, 1]],
        np.zeros((3, 3)),
    ], dtype)
    expected[~valid] = 0
    np.testing.assert_array_equal(stress, expected, strict=True)


def test_energy_variation(dtype):
    strain = np.array([[[[2, -1, 3], [-1, 4, 1], [3, 1, -2]]]], dtype) / 8
    stress = fem_stvk_stress(strain, np.array([3], dtype), np.array([2], dtype), np.array([True]))
    np.testing.assert_array_equal(stress, stress.swapaxes(-1, -2))

    def energy(tensor):
        return 1.5 * np.diagonal(tensor, axis1=-2, axis2=-1).sum() ** 2 + 2 * np.sum(tensor**2)

    for row, column in zip(*np.triu_indices(3), strict=True):
        delta = np.zeros_like(strain)
        delta[..., row, column] = delta[..., column, row] = 1 / 16
        assert energy(strain + delta) - energy(strain - delta) == 2 * np.sum(stress * delta)


def test_green_strain_response(dtype):
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype)
    mapping = np.array([[2, 1, 0], [0, 1, 0], [0, 0, 0.5]], dtype)
    gradient = np.array([[rotation, mapping, rotation @ mapping, np.zeros((3, 3)), mapping]], dtype)
    valid = np.array([True, True, True, True, False])
    strain = fem_green_strain(gradient, valid)
    stress = fem_stvk_stress(strain, np.full(5, 2, dtype), np.full(5, 3, dtype), valid)
    mixed = [[12.25, 6, 0], [6, 6.25, 0], [0, 0, 1]]
    zero = np.zeros((3, 3))
    expected = np.array([[zero, mixed, mixed, -6 * np.eye(3), zero]], dtype)
    np.testing.assert_array_equal(stress, expected, strict=True)


def test_input_contract(dtype):
    strain = np.zeros((7, 2, 3, 3), dtype)
    material = np.ones(2, dtype)
    valid = np.ones(2, bool)
    with pytest.raises(ValueError):
        fem_stvk_stress(strain[0], material, material, valid)
    with pytest.raises(ValueError):
        fem_stvk_stress(strain, np.ones(7, dtype), material, valid)
    with pytest.raises(ValueError):
        fem_stvk_stress(strain, material, material[None, :], valid)
    with pytest.raises(TypeError):
        fem_stvk_stress(strain, material.astype(int), material, valid)
    with pytest.raises(TypeError):
        fem_stvk_stress(strain, material, material, valid.astype(int))


def _check(inputs, expected):
    from neuron_sim.fem.material.fem_stvk_stress import kernel
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only(), np.errstate(all='raise'):
        result = kernel.fem_stvk_stress(*inputs)
    np.testing.assert_array_equal(result, expected, strict=True)
    np.testing.assert_array_equal(result, numpy_ref(*inputs), strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('strain, first, second', [
    (np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3))),
    (np.eye(3) / 4, 3 * np.eye(3), 3.5 * np.eye(3)),
    (-np.eye(3) / 2, -6 * np.eye(3), -7 * np.eye(3)),
    (np.diag([0, 0.5, 0]), np.diag([1, 4, 1]), np.diag([2, 3, 2])),
    (np.diag([1, -1, 0]), np.diag([6, -6, 0]), np.diag([2, -2, 0])),
    ([[0.5, -0.25, 0.125], [-0.25, -0.25, 0.5], [0.125, 0.5, 1]],
     [[5.5, -1.5, 0.75], [-1.5, 1, 3], [0.75, 3, 8.5]],
     [[6, -0.5, 0.25], [-0.5, 4.5, 1], [0.25, 1, 7]]),
], ids=['zero', 'expansion', 'collapse', 'axial', 'traceless', 'mixed'])
def test_adjacent_materials(strain, first, second):
    inputs = (np.array([[strain, strain]], np.float32), np.array([2, 4], np.float32),
              np.array([3, 1], np.float32), np.array([True, True]))
    _check(inputs, np.array([[first, second]], np.float32))


@pytest.mark.simulator
@pytest.mark.parametrize('row, column', [(0, 1), (0, 2), (1, 2)])
def test_pure_shear(row, column):
    strain = np.zeros((1, 2, 3, 3), np.float32)
    strain[..., row, column] = strain[..., column, row] = -0.25
    expected = np.zeros_like(strain)
    expected[..., row, column] = expected[..., column, row] = [-1.5, -0.5]
    _check((strain, np.array([2, 4], np.float32), np.array([3, 1], np.float32), True), expected)


@pytest.mark.simulator
def test_reference_validity_not_current_collapse():
    strain = np.broadcast_to(-0.5 * np.eye(3, dtype=np.float32), (2, 2, 3, 3))
    valid = np.array([[True, False], [False, True]])
    expected = np.zeros_like(strain)
    expected[0, 0] = -6 * np.eye(3)
    expected[1, 1] = -7 * np.eye(3)
    _check((strain, np.array([2, 4], np.float32), np.array([3, 1], np.float32), valid), expected)


def _batch(nenv, order, scale):
    factors = np.arange(1, nenv + 1, dtype=np.float32)[:, None, None, None] * scale
    base = np.array([[1, 1, -2], [1, 0, 3], [-2, 3, 0]], np.float32)
    strain = np.broadcast_to(factors * base, (nenv, 4, 3, 3)).copy()
    lame_lambda = np.array([1, 4, 1, np.nan], np.float32)[order]
    lame_mu = np.array([2, 2, 3, np.inf], np.float32)[order]
    valid = np.ones((nenv, 4), bool)
    valid[1::3, 1] = False
    valid[:, 3] = False
    strain[~valid] = [np.inf, np.nan, np.finfo(np.float32).max]
    expected = factors * np.array([
        [[5, 4, -8], [4, 1, 12], [-8, 12, 1]],
        [[8, 4, -8], [4, 4, 12], [-8, 12, 4]],
        [[7, 6, -12], [6, 1, 18], [-12, 18, 1]],
        np.zeros((3, 3)),
    ], np.float32)[order]
    expected[~valid] = 0
    return (strain, lame_lambda, lame_mu, valid), expected


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_runtime_isolation(nenv):
    from neuron_sim.fem.material.fem_stvk_stress import kernel

    program = kernel.build(rows=4)
    assert program.reads == ('strain', 'lame_lambda', 'lame_mu', 'valid')
    assert program.writes == ('stress',)
    with patch.object(kernel, 'build', return_value=program), patch.object(
        program, 'simulate_batch', wraps=program.simulate_batch,
    ) as launch:
        for order, scale in [([0, 1, 2, 3], 1 / 16), ([2, 0, 1, 3], 1 / 16), ([2, 0, 1, 3], -1 / 8)]:
            inputs, expected = _batch(nenv, order, scale)
            for field in inputs:
                field.setflags(write=False)
            _check(inputs, expected)
        assert launch.call_count == 3 * ((nenv + 127) // 128)


@pytest.mark.compiled
def test_compiled(tmp_path):
    from neuron_sim.fem.material.fem_stvk_stress import kernel

    program = kernel.build(G=2, rows=4)
    inputs, expected = _batch(129, [0, 1, 2, 3], 1 / 16)
    args = []
    for field, shape, dtype in zip(inputs, program.shapes, program.dtypes, strict=True):
        packed = np.zeros(shape, dtype)
        packed.reshape(256, 4, -1)[:129] = field.reshape(-1, 4, shape[-1])
        args.append(packed)
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    neff, result = compile_trn2(program.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    stress = result.reshape(256, 4, 3, 3)
    np.testing.assert_array_equal(stress[:129], expected, strict=True)
    np.testing.assert_array_equal(stress[129:], 0)


SHEAR = np.array([[0, -2, 1], [-2, 0, 3], [1, 3, 0]], np.float32) / 16
STRETCH = np.diag(np.array([4, -1, 2], np.float32)) / 16
MIXED = SHEAR + STRETCH


def _closed_form(strain, lame_lambda, lame_mu, valid):
    expected = np.zeros_like(strain)
    for env, row in zip(*np.nonzero(valid), strict=True):
        (xx, xy, xz), (_, yy, yz), (_, _, zz) = strain[env, row]
        pressure = lame_lambda[row] * (xx + yy + zz)
        scale = 2 * lame_mu[row]
        expected[env, row] = [
            [pressure + scale * xx, scale * xy, scale * xz],
            [scale * xy, pressure + scale * yy, scale * yz],
            [scale * xz, scale * yz, pressure + scale * zz],
        ]
    return expected


@pytest.fixture(params=[1, 7, 129])
def frame(request):
    nenv = request.param
    factors = np.arange(1, nenv + 1, dtype=np.float32)[:, None, None, None]
    strain = factors * np.stack([MIXED, MIXED, -MIXED, MIXED])
    return (strain, np.array([2, 4, 2, 2], np.float32), np.array([3, 1, 3, 1], np.float32),
            np.ones((nenv, 4), bool))


@pytest.fixture
def compiled(tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    from tests.support.compiled import compile_trn2

    from neuron_sim.fem.material.fem_stvk_stress import kernel

    program = kernel.build(G=1, rows=4)
    assert program.reads == ('strain', 'lame_lambda', 'lame_mu', 'valid')
    assert program.writes == ('stress',)

    def run(label, strain, lame_lambda, lame_mu, valid):
        nenv = len(strain)
        data = SimpleNamespace(nenv=nenv, strain=strain, valid=valid,
                               lame_lambda=np.broadcast_to(lame_lambda, valid.shape),
                               lame_mu=np.broadcast_to(lame_mu, valid.shape))
        expected = _closed_form(strain, lame_lambda, lame_mu, valid)
        np.testing.assert_array_equal(numpy_ref(strain, lame_lambda, lame_mu, valid), expected, strict=True)
        fields = (strain.reshape(nenv, 1, 4, 9), data.lame_lambda[:, None, :, None],
                  data.lame_mu[:, None, :, None], valid[:, None, :, None].astype(np.int32))
        chunks = []
        for start, args in zip(range(0, nenv, 128), program.batches(data), strict=True):
            count = min(128, nenv - start)
            indices = np.pad(np.arange(start, start + count), (0, 128 - count))
            for arg, field in zip(args, fields, strict=True):
                np.testing.assert_array_equal(arg, field[indices], strict=True)
            folder = tmp_path / f'{label}-{start}'
            folder.mkdir()
            neff, output = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
            np.testing.assert_array_equal(output, expected[indices].reshape(128, 1, 4, 9), strict=True)
            chunks.append(output[:count].reshape(count, 4, 3, 3))
        actual = np.concatenate(chunks)
        np.testing.assert_array_equal(actual, expected, strict=True)
        return actual

    return run


@pytest.mark.compiled
def test_tensor_sequence(frame, compiled):
    strain, *materials = frame
    factors = np.arange(1, len(strain) + 1, dtype=np.float32)[:, None, None, None]
    shear = compiled('shear', factors * np.stack([SHEAR] * 4), *materials)
    stretch = compiled('stretch', factors * np.stack([STRETCH] * 4), *materials)
    mixed = compiled('mixed', factors * np.stack([MIXED] * 4), *materials)
    np.testing.assert_array_equal(mixed, shear + stretch)


@pytest.mark.compiled
def test_material_rebinding(frame, compiled):
    _, lame_lambda, lame_mu, _ = frame
    baseline = compiled('baseline', *frame)
    lame_lambda[1] = 2
    changed = compiled('lambda', *frame)
    np.testing.assert_array_equal(changed[:, 1], baseline[:, 3])
    lame_mu[1] = 3
    matched = compiled('mu', *frame)
    np.testing.assert_array_equal(matched[:, 1], baseline[:, 0])
    np.testing.assert_array_equal(matched[:, 2], -matched[:, 0])


@pytest.mark.compiled
def test_reference_validity(frame, compiled):
    strain, lame_lambda, lame_mu, valid = frame
    strain[:, 2] = -0.5 * np.eye(3)
    baseline = compiled('collapse', *frame)
    valid[::2, 2] = False
    valid[1::2, 0] = False
    valid[:, 3] = False
    masked = compiled('mask', *frame)
    np.testing.assert_array_equal(masked[valid], baseline[valid])
    strain[~valid] = [np.inf, np.nan, np.finfo(np.float32).max]
    lame_lambda[3], lame_mu[3] = np.nan, np.inf
    np.testing.assert_array_equal(compiled('nonfinite', *frame), masked)


@pytest.mark.compiled
def test_last_environment(frame, compiled):
    strain, *_ = frame
    baseline = compiled('before', *frame)
    strain[-1, 1] = 0
    updated = compiled('last', *frame)
    np.testing.assert_array_equal(updated[:-1], baseline[:-1])
    np.testing.assert_array_equal(updated[-1, 1], 0)
