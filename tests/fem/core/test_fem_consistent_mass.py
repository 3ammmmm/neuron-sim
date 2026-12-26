"""Check both physical execution paths against the float32 consistent mass reference."""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.core.fem_consistent_mass.reference import run as numpy_ref
from neuron_sim.fem.core.fem_consistent_mass.reference import run
from tests.support import compiled

REFERENCE = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3], [2, -1, 4],
                      [0, 0, -2], [1, 2, 0], [5, 5, 5]], np.float32)
TETS = np.array([[0, 1, 2, 3], [3, 4, 2, 1], [2, 1, 0, 5], [0, 1, 2, 6]])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, monkeypatch, tmp_path):
    from neuron_sim.fem.core.fem_consistent_mass import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled.namespace()
        launches = count()

    def compare(kernel, reference, tets, density, velocity, acceleration, valid=True, fixed=False):
        assert 0 < kernel.sbuf_peak <= CAPACITY
        expected = numpy_ref(reference, tets, density, velocity, acceleration, valid, fixed)
        assert kernel.writes == expected._fields[1:]
        batches = 0

        def launch(*args):
            nonlocal batches
            if request.param == 'nki':
                results = fem.MassKernel.simulate_batch(kernel, *args)
            else:
                folder = tmp_path / str(next(launches))
                folder.mkdir()
                neff, results = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                         simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                assert compiler['instruction_counts'](folder)['TENSOR_TENSOR'] > 0
            for tile, ref in zip(results, expected[1:], strict=True):
                assert tile.shape == (128, kernel.G, ref.shape[1], 1 if ref.ndim == 2 else 3)
                assert tile.dtype == (np.int32 if ref.dtype == np.bool_ else np.float32)
                if ref.dtype == np.bool_:
                    assert ((tile == 0) | (tile == 1)).all()
            batches += 1
            return results

        monkeypatch.setattr(kernel, 'simulate_batch', launch)
        actual = kernel.run(density, velocity, acceleration, valid, fixed)
        width = 128 * kernel.G
        assert batches == (len(velocity) + width - 1) // width
        for name, result, ref in zip(expected._fields, actual, expected, strict=True):
            assert result.shape == ref.shape and result.dtype == ref.dtype
            if ref.dtype == np.bool_:
                np.testing.assert_array_equal(result, ref)
                continue
            assert ref.dtype == np.float32
            np.testing.assert_array_equal(result[ref == 0], 0)
            error = abs(result.astype(float) - ref)
            ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(ref.astype(float))))
            worst = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio.max() <= 1, (name, worst, ratio.max())
        return actual

    return compare


@pytest.mark.simulator
def test_off_diagonal(check):
    from neuron_sim.fem.core.fem_consistent_mass import kernel as fem

    reference, tets = REFERENCE[:4], TETS[:1]
    velocity = np.zeros((1, 4, 3), np.float32)
    acceleration = np.zeros_like(velocity)
    velocity[0, 2, 0] = 1
    acceleration[0, 1, 2] = -2
    result = check(fem.build(reference, tets), reference, tets, 20, velocity, acceleration, fixed=[True, True, False])
    np.testing.assert_array_equal(result.momentum[0, :, 0], [1, 1, 2, 1])
    np.testing.assert_array_equal(result.inertia[0, :, 2], [-2, -4, -2, -2])
    np.testing.assert_array_equal(result.kinetic_energy, [[1]])
    assert result.fixed_valid[..., 1].all()


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared(check, nenv):
    from neuron_sim.fem.core.fem_consistent_mass import kernel as fem

    rng = np.random.default_rng(121)
    reference = REFERENCE @ np.array([[1, .25, 0], [-.5, 1, .5], [.25, 0, 1]], np.float32) + 3
    velocity, acceleration = rng.normal(size=(2, nenv, len(reference), 3)).astype(np.float32)
    density = rng.uniform(.1, 6, (nenv, len(TETS))).astype(np.float32)
    valid = rng.random(density.shape) > .3
    valid[-1] = True
    fixed = rng.random(velocity.shape) < .5
    result = check(fem.build(reference, TETS), reference, TETS, density, velocity, acceleration, valid, fixed)
    assert not result.valid[:, -1].any()
    assert not result.fixed_valid[:, -1].any()
    np.testing.assert_array_equal(result.momentum[:, -1], 0)
    np.testing.assert_array_equal(result.inertia[:, -1], 0)
    np.testing.assert_array_equal(result.kinetic_energy[~result.valid], 0)


@pytest.mark.simulator
def test_reversed_translation(check):
    from neuron_sim.fem.core.fem_consistent_mass import kernel as fem

    tets = TETS[:1, [1, 0, 2, 3]]
    velocity = np.full_like(REFERENCE, [2, -1, 3])[None]
    result = check(fem.build(REFERENCE, tets), REFERENCE, tets, 20, velocity, -velocity)
    np.testing.assert_array_equal(result.momentum[:, :4], 5 * velocity[:, :4])
    np.testing.assert_array_equal(result.kinetic_energy, [[140]])


@pytest.mark.simulator
def test_masked_density(check):
    from neuron_sim.fem.core.fem_consistent_mass import kernel as fem

    velocity = REFERENCE[None].copy()
    velocity[:, 4:] = np.nan
    result = check(fem.build(REFERENCE, TETS), REFERENCE, TETS, [1, np.nan, 0, np.inf], velocity, -velocity,
                   [True, False, True, True], True)
    np.testing.assert_array_equal(result.valid, [[True, False, True, False]])
    np.testing.assert_array_equal(result.kinetic_energy[:, 1:], 0)
    assert not result.fixed_valid[:, 4:].any()


@pytest.mark.simulator
def test_zero_motion(check):
    from neuron_sim.fem.core.fem_consistent_mass import kernel as fem

    velocity = np.zeros((7, len(REFERENCE), 3), np.float32)
    density = np.arange(7, dtype=np.float32)[:, None]
    result = check(fem.build(REFERENCE, TETS), REFERENCE, TETS, density, velocity, velocity, fixed=True)
    assert not result.fixed_valid[0].any()
    assert result.fixed_valid[1:, :6].all()
    np.testing.assert_array_equal(result.momentum, 0)


@pytest.mark.simulator
def test_dynamic_density(check):
    from neuron_sim.fem.core.fem_consistent_mass import kernel as fem

    kernel = fem.build(REFERENCE, TETS, G=2)
    velocity = np.broadcast_to(REFERENCE, (129, *REFERENCE.shape))
    density = np.ones((129, len(TETS)), np.float32)
    before = check(kernel, REFERENCE, TETS, density, velocity, -velocity)
    density[-1, 1] = 3
    after = check(kernel, REFERENCE, TETS, density, velocity, -velocity)
    np.testing.assert_array_equal(before.momentum[:-1], after.momentum[:-1])
    changed = (before.momentum[-1] != after.momentum[-1]).any(axis=1)
    np.testing.assert_array_equal(np.flatnonzero(changed), [1, 2, 3, 4])


@pytest.mark.simulator
def test_empty_and_invalid_inputs():
    from neuron_sim.fem.core.fem_consistent_mass import kernel as fem

    velocity = REFERENCE[None]
    result = fem.fem_consistent_mass(REFERENCE, TETS[:0], 1, velocity, velocity, fixed=True)
    assert result.element_mass.shape == (1, 0)
    np.testing.assert_array_equal(result.inertia, 0)
    assert not result.fixed_valid.any()
    with pytest.raises(ValueError, match='density'):
        fem.build(REFERENCE, TETS).run(-1, velocity, velocity)
    with pytest.raises(IndexError):
        fem.build(REFERENCE, TETS - 1)


@pytest.fixture(params=[np.float32, np.float64])
def mesh(request):
    reference = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3], [2, 1, 4], [0, 0, -6], [1, 2, 0], [4, 5, 6]],
        dtype=request.param,
    )
    return reference, np.array([[0, 1, 2, 3], [3, 1, 4, 2], [0, 1, 2, 5], [0, 1, 2, 6]])


def dense(reference, tets, density, velocity, acceleration, enabled, fixed):
    """Integrate basis products at the four degree-two tetrahedral quadrature points."""
    homogeneous = np.column_stack((reference.astype(np.float64), np.ones(len(reference))))
    volume = np.abs(np.linalg.det(homogeneous[tets])) / 6
    valid = enabled & (volume > 0)
    mass = np.where(valid, density, 0) * volume
    basis = np.eye(4) / np.sqrt(5) + (1 - 1 / np.sqrt(5)) / 4
    gram = basis.T @ basis / 4
    matrix = np.zeros((len(velocity), len(reference), len(reference)))
    energy = np.zeros_like(mass)
    for elem, nodes in enumerate(tets):
        block = mass[:, elem, None, None] * gram
        matrix[:, nodes[:, None], nodes] += block
        local = velocity[:, nodes].astype(np.float64)
        energy[:, elem] = 0.5 * np.einsum('eia,eij,eja->e', local, block, local)
    supported = matrix.diagonal(axis1=1, axis2=2) > 0
    return volume, mass, valid, matrix @ velocity, matrix @ acceleration, energy, fixed & supported[..., None]


def reference_check(actual, expected, dtype):
    assert actual.shape == expected.shape
    if expected.dtype == np.bool_:
        np.testing.assert_array_equal(actual, expected, strict=True)
        return
    assert actual.dtype == dtype
    bound = 16 * np.finfo(dtype).eps * (np.abs(expected) + 1)
    ratio = np.abs(actual - expected) / bound
    assert ratio.max() <= 1
    np.testing.assert_array_equal(actual[expected == 0], 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('skew', [False, True])
def test_dense_assembly(mesh, nenv, skew):
    reference, tets = mesh
    dtype = reference.dtype
    if skew:
        tets = tets[:3, ::-1]
        reference = reference @ np.array([[1, .25, -.5], [.125, 1, .25], [.5, 0, 1]], dtype=dtype) + 2
    rng = np.random.default_rng(21021)
    shape = (nenv, len(reference), 3)
    velocity = rng.normal(size=shape).astype(dtype)
    acceleration = rng.normal(size=shape).astype(dtype)
    density = rng.uniform(0.2, 5, (nenv, len(tets))).astype(dtype)
    enabled = rng.random(density.shape) > 0.25
    enabled[0] = True
    fixed = rng.random(shape) < 0.4
    args = reference, tets, density, velocity, acceleration, enabled, fixed
    result = run(*args)
    expected = dense(*args)
    for actual, target in zip(result, expected, strict=True):
        reference_check(actual, target, dtype)
    total = 0.5 * np.sum(velocity.astype(np.float64) * result.momentum, axis=(1, 2))
    reference_check(result.kinetic_energy.sum(axis=1), total, dtype)


def test_rigid_translation(mesh):
    reference, tets = mesh
    velocity = np.full_like(reference, [2, -1, 3])[None]
    result = run(reference, tets[:1], 20, velocity, -velocity)
    np.testing.assert_array_equal(result.momentum[:, :4], 5 * velocity[:, :4])
    np.testing.assert_array_equal(result.inertia, -result.momentum)
    np.testing.assert_array_equal(result.kinetic_energy, [[140]])


@pytest.mark.parametrize('corner', range(4))
def test_single_corner(mesh, corner):
    reference, tets = mesh
    velocity = np.zeros_like(reference)[None]
    acceleration = np.zeros_like(velocity)
    velocity[0, corner] = [2, -1, 3]
    acceleration[0, (corner + 1) % 4] = [-4, 2, 1]
    fixed = np.zeros_like(velocity, dtype=bool)
    fixed[0, corner, 0] = True
    fixed[0, :, 2] = True
    result = run(reference, tets[:1], 20, velocity, acceleration, fixed=fixed)
    for field, action in [(velocity, result.momentum), (acceleration, result.inertia)]:
        expected = field.copy()
        expected[:, :4] += field.sum(axis=1, keepdims=True)
        np.testing.assert_array_equal(action, expected)
        assert not np.array_equal(action, 5 * field)
    np.testing.assert_array_equal(result.kinetic_energy, [[14]])
    expected_fixed = fixed.copy()
    expected_fixed[:, 4:] = False
    np.testing.assert_array_equal(result.fixed_valid, expected_fixed)


def test_masked_degenerate_and_massless(mesh):
    reference, tets = mesh
    field = np.zeros_like(reference)[None]
    field[:, 4:] = np.nan
    result = run(reference, tets, [2, np.nan, 0, np.nan], field, field, [True, False, True, True], True)
    np.testing.assert_array_equal(result.valid, [[True, False, True, False]])
    np.testing.assert_array_equal(result.element_mass, [[2, 0, 0, 0]])
    np.testing.assert_array_equal(result.fixed_valid[:, :4], True)
    np.testing.assert_array_equal(result.fixed_valid[:, 4:], False)
    for action in (result.momentum, result.inertia, result.kinetic_energy):
        np.testing.assert_array_equal(action, 0)


def test_empty_topology(mesh):
    reference, tets = mesh
    field = np.ones_like(reference)[None]
    result = run(reference, tets[:0], 1, field, field, fixed=True)
    assert result.kinetic_energy.shape == result.valid.shape == (1, 0)
    for action in (result.momentum, result.inertia, result.fixed_valid):
        assert action.shape == field.shape
        np.testing.assert_array_equal(action, 0)


@pytest.mark.parametrize('density', [-1, np.inf, np.nan])
def test_bad_density(mesh, density):
    reference, tets = mesh
    with pytest.raises(ValueError, match='density'):
        run(reference, tets, density, reference[None], reference[None])
