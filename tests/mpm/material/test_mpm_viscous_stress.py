"""Compare both device paths with the reference and closed-form affine fields.
"""

from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.core.mpm_quadratic_transfer.reference import run as reference_run
from neuron_sim.mpm.material.mpm_viscous_stress.reference import scatter


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize('field', ['translation', 'rotation', 'shear', 'expansion', 'compression', 'extension'])
def test_reference_affine(dtype, field):
    stencil = reference_run(np.array([[[2.25, 1.75, 2]]], dtype), np.ones((1, 1), dtype), np.zeros((1, 1, 3), dtype),
                            np.ones((1, 1), bool), (0, 0, 0), 1, (5, 5, 5), 0)
    flow = np.zeros((3, 3), dtype)
    rate = np.zeros_like(flow)
    stress = np.zeros_like(flow)
    divergence = power = 0
    if field == 'rotation':
        flow[0, 2], flow[2, 0] = 2, -2
    elif field == 'shear':
        flow[0, 1] = 4
        rate[0, 1] = rate[1, 0] = 2
        stress[0, 1] = stress[1, 0] = 8
        power = 16
    elif field in ('expansion', 'compression'):
        speed = 2 if field == 'expansion' else -2
        np.fill_diagonal(flow, speed)
        np.fill_diagonal(stress, 9 * speed)
        divergence, power = 3 * speed, 54
    elif field == 'extension':
        flow[0, 0], flow[1, 1] = 1, -1
        rate[:] = flow
        stress[:] = 4 * flow
        power = 4

    coords = np.indices((5, 5, 5), dtype=dtype).reshape(3, -1)
    velocity = (flow @ coords).T[None] + np.array([1, -2, 3], dtype)
    result = scatter(velocity, stencil.node_index, stencil.weight_gradient, 0.5, 2, 3,
                     np.ones((1, 1), bool), stencil.neighbor_valid)
    for actual, expected in zip(result[:-1], (flow, rate, divergence, stress, power), strict=True):
        np.testing.assert_array_equal(actual, np.array([[expected]], dtype), strict=True)
    np.testing.assert_array_equal(result.grid_force.sum(axis=1), 0)
    assert (velocity * result.grid_force).sum() == -power
    if power == 0:
        np.testing.assert_array_equal(result.grid_force, 0)


def reference(velocity, index, gradient, volume, shear, bulk, valid, inside):
    flow = np.zeros((*valid.shape, 3, 3))
    rate = np.zeros_like(flow)
    stress = np.zeros_like(flow)
    divergence = np.zeros(valid.shape)
    power = np.zeros(valid.shape)
    force = np.zeros(velocity.shape)
    magnitude = np.zeros_like(force)
    for env, particle in zip(*np.nonzero(valid), strict=True):
        key = env, particle
        slots = inside[key]
        nodes = index[key][slots]
        slopes = gradient[key][slots].astype(float)
        local = velocity[env, nodes].astype(float).T @ slopes
        flow[key] = local
        trace = np.trace(local)
        divergence[key] = trace
        for row in range(3):
            for col in range(3):
                sym = (local[row, col] + local[col, row]) / 2
                rate[key][row, col] = sym - (trace / 3 if row == col else 0)
                value = 2 * float(shear[key]) * sym
                if row == col:
                    value += (float(bulk[key]) - 2 * float(shear[key]) / 3) * trace
                stress[key][row, col] = value
        power[key] = volume[key] * np.sum(stress[key] * local)
        for node, slope in zip(nodes, slopes, strict=True):
            contribution = -volume[key] * (slope @ stress[key])
            force[env, node] += contribution
            magnitude[env, node] += abs(contribution)
    return (flow, rate, divergence, stress, power, force), magnitude


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_nodes(dtype, nenv):
    rng = np.random.default_rng(42)
    shape = (nenv, 5)
    velocity = rng.integers(-4, 5, (nenv, 4, 3)).astype(dtype) * 3
    index = np.tile([0, 1, 2, 1, 3], (*shape, 1))
    gradient = rng.integers(-2, 3, (*index.shape, 3)).astype(dtype) / 4
    valid = rng.random(shape) > 0.15
    inside = rng.random(index.shape) > 0.2
    index[~inside] = -1
    gradient[~inside] = np.nan
    volume, shear, bulk = rng.integers(0, 5, (3, *shape)).astype(dtype) / 4
    shear *= 3
    args = velocity, index, gradient, volume, shear, bulk, valid, inside
    expected, _ = reference(*args)
    result = scatter(*args)
    for actual, target in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, target.astype(dtype), strict=True)
    assert (result.dissipation >= 0).all()
    np.testing.assert_array_equal((velocity * result.grid_force).sum((1, 2)), -result.dissipation.sum(1))


def test_float32_error_bounds():
    rng = np.random.default_rng(24)
    shape = (129, 4)
    index = rng.integers(0, 6, (*shape, 27))
    velocity = rng.uniform(-1, 1, (129, 6, 3)).astype(np.float32)
    gradient = rng.uniform(-0.125, 0.125, (*index.shape, 3)).astype(np.float32)
    materials = rng.random((3, *shape), dtype=np.float32)
    args = velocity, index, gradient, *materials, np.ones(shape, bool), np.ones(index.shape, bool)
    expected, magnitude = reference(*args)
    result = scatter(*args)
    ratios = []
    for actual, target in zip(result, expected, strict=True):
        assert actual.dtype == np.float32
        scale = magnitude if actual is result.grid_force else abs(target)
        bound = 16 * np.finfo(np.float32).eps * (scale + 1)
        ratios.append(np.max(abs(actual - target) / bound))
    assert np.all(np.array(ratios) <= 1)


@pytest.mark.parametrize('reason', ['disabled', 'masked', 'zero_gradient', 'empty'])
def test_no_support(dtype, reason):
    shape = (1, 2, 0 if reason == 'empty' else 3)
    gradient = np.full((*shape, 3), 0 if reason == 'zero_gradient' else np.nan, dtype)
    result = scatter(np.empty((1, 0, 3), dtype), np.full(shape, -1), gradient, np.nan, np.nan, np.nan,
                     np.full(shape[:2], reason != 'disabled'), np.full(shape, reason != 'masked'))
    for actual in result:
        assert actual.dtype == dtype
        np.testing.assert_array_equal(actual, 0)


def test_particle_materials(dtype):
    velocity = np.array([[[0, 2, 0], [np.nan] * 3]], dtype)
    index = np.array([[[0], [0], [1], [-1]]])
    gradient = np.tile(np.array([1, 0, 0], dtype), (*index.shape, 1))
    result = scatter(velocity, index, gradient, [2, 3, np.nan, np.nan], [0, 4, np.nan, np.nan], 1,
                     np.array([[True, True, False, False]]), np.ones(index.shape, bool))
    np.testing.assert_array_equal(result.dissipation, [[0, 48, 0, 0]])
    np.testing.assert_array_equal(result.grid_force, [[[0, -24, 0], [0, 0, 0]]])
    for field in result[:-1]:
        np.testing.assert_array_equal(field[:, 2:], 0)


@pytest.mark.parametrize('node', [-1, 2])
def test_bad_active_node(dtype, node):
    with pytest.raises(IndexError, match='outside grid'):
        scatter(np.zeros((1, 2, 3), dtype), np.array([[[node]]]), np.ones((1, 1, 1, 3), dtype),
                1, 1, 1, np.ones((1, 1), bool), np.ones((1, 1, 1), bool))


def _sample(nenv, seed=124):
    rng = np.random.default_rng(seed)
    shape = (nenv, 4)
    grid = rng.uniform(-1, 1, (nenv, 5, 3)).astype(np.float32)
    index = rng.integers(0, 5, (*shape, 5), dtype=np.int32)
    index[:, :, 0] = index[:, :, 3] = 2
    slopes = rng.uniform(-.5, .5, (*index.shape, 3)).astype(np.float32)
    volume, shear, bulk = rng.uniform(.1, 1, (3, *shape)).astype(np.float32)
    return SimpleNamespace(nenv=nenv, grid_velocity=grid, node_index=index, weight_gradient=slopes,
                           volume=volume, shear_viscosity=shear, bulk_viscosity=bulk,
                           particle_valid=np.ones(shape, bool), neighbor_valid=np.ones_like(index, bool))


def _bounds(data, ref):
    active = data.particle_valid[..., None] & data.neighbor_valid & np.any(data.weight_gradient != 0, axis=-1)
    env, particle, slot = np.nonzero(active)
    node = data.node_index[env, particle, slot]
    slope = data.weight_gradient[env, particle, slot]
    scales = [np.abs(value.astype(np.float64)) for value in ref]
    scales[0].fill(0)
    np.add.at(scales[0], (env, particle), abs(data.grid_velocity[env, node, :, None] * slope[:, None, :]))
    scales[2] = np.trace(abs(ref.velocity_gradient.astype(np.float64)), axis1=-2, axis2=-1)
    scales[-1].fill(0)
    traction = (ref.stress[env, particle] @ slope[..., None])[..., 0]
    np.add.at(scales[-1], (env, node), abs(data.volume[env, particle, None] * traction))
    return active.any(axis=-1), [16 * np.finfo(np.float32).eps * (scale + 1) for scale in scales]


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def kernel_run(request, tmp_path, monkeypatch):
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only
    from neuron_sim.mpm.material.mpm_viscous_stress.kernel import BINDING, build

    kernel = build(nnode=5, nparticle=4, nneighbor=5)
    launches = count()
    assert 0 < kernel.sbuf_peak <= CAPACITY
    assert kernel.instructions['DMA'] == 14
    if request.param == 'level2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support.compiled import compile_trn2, instruction_counts

    def check(data):
        ref = scatter(*(getattr(data, name) for name in BINDING.reads))
        assert kernel.writes == ref._fields
        supported, bounds = _bounds(data, ref)
        batches = []
        for args in kernel.batches(data):
            if request.param == 'level1':
                with simulator_only():
                    outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / str(next(launches))
                folder.mkdir()
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                assert instruction_counts(folder)['GATHER'] == 3
            batches.append(outputs)
        assert len(batches) == (data.nenv + 127) // 128
        results = []
        for name, parts, expected, bound in zip(kernel.writes, zip(*batches, strict=True), ref, bounds, strict=True):
            assert all(part.shape[:2] == (128, 1) and part.dtype == np.float32 for part in parts)
            physical = np.concatenate(parts).reshape(-1, *expected.shape[1:])
            actual, padding = physical[:data.nenv], physical[data.nenv:]
            np.testing.assert_array_equal(padding, np.broadcast_to(actual[0], padding.shape), strict=True)
            assert np.isfinite(actual).all()
            error = abs(actual.astype(np.float64) - expected)
            ratio = error / bound
            assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape))
            if name != 'grid_force':
                np.testing.assert_array_equal(actual[~supported].view(np.uint32), 0)
            np.testing.assert_array_equal(actual[expected == 0], 0)
            results.append(actual)
        return type(ref)(*results)

    return check


@pytest.mark.simulator
@pytest.mark.parametrize('field', ['translation', 'rotation', 'shear', 'expansion', 'compression', 'extension'])
def test_kernel_affine(kernel_run, field):
    data = _sample(1)
    flow = np.zeros((3, 3), np.float32)
    stress = np.zeros_like(flow)
    power = 0
    if field == 'rotation':
        flow[0, 2], flow[2, 0] = 2, -2
    elif field == 'shear':
        flow[0, 1] = 4
        stress[0, 1] = stress[1, 0] = 8
        power = 16
    elif field in ('expansion', 'compression'):
        speed = 2 if field == 'expansion' else -2
        np.fill_diagonal(flow, speed)
        np.fill_diagonal(stress, 9 * speed)
        power = 54
    elif field == 'extension':
        flow[0, 0], flow[1, 1] = 1, -1
        stress[:] = 4 * flow
        power = 4
    data.grid_velocity[:] = [1, -2, 3]
    data.grid_velocity[:, 1:4] += flow.T
    data.node_index[:] = np.arange(5)
    data.weight_gradient[:] = [[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]
    data.volume.fill(.5)
    data.shear_viscosity.fill(2)
    data.bulk_viscosity.fill(3)
    result = kernel_run(data)
    np.testing.assert_array_equal(result.velocity_gradient[0, 0], flow)
    np.testing.assert_array_equal(result.stress[0, 0], stress)
    np.testing.assert_array_equal(result.dissipation, power)
    assert np.sum(result.grid_force * data.grid_velocity) == -4 * power


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_repeated_nodes(kernel_run, nenv):
    data = _sample(nenv)
    result = kernel_run(data)
    assert np.all(result.dissipation >= 0)
    assert np.any(result.grid_force[:, 2] != 0)


@pytest.mark.simulator
@pytest.mark.parametrize('kind', ['particle', 'neighbor', 'zero_gradient', 'mixed'])
def test_invalid_slots(kernel_run, kind):
    data = _sample(7)
    data.node_index %= 4
    data.grid_velocity[:, 4] = [np.nan, np.inf, -np.inf]
    if kind in ('particle', 'mixed'):
        data.particle_valid[:, 0] = False
    if kind in ('neighbor', 'mixed'):
        data.neighbor_valid[:, 1] = False
        data.neighbor_valid[::2, 3, 1:4] = False
    if kind in ('zero_gradient', 'mixed'):
        data.weight_gradient[:, 2] = -0.
        data.node_index[:, 2] = [4, -1, 5, 555, 0]
    invalid = ~data.particle_valid[..., None] | ~data.neighbor_valid
    data.node_index[invalid] = -999
    data.weight_gradient[invalid] = np.nan
    unsupported = ~np.any(~invalid & np.any(data.weight_gradient != 0, axis=-1), axis=-1)
    data.volume[unsupported] = np.nan
    data.shear_viscosity[unsupported] = np.inf
    data.bulk_viscosity[unsupported] = -np.inf
    np.testing.assert_array_equal(kernel_run(data).grid_force[:, 4].view(np.uint32), 0)


@pytest.mark.simulator
def test_runtime_material_and_velocity(kernel_run):
    data = _sample(7, 983)
    before = kernel_run(data)
    data.volume[0] = 0
    data.shear_viscosity[1] = 0
    data.bulk_viscosity[2] = 0
    data.grid_velocity[3, 2] *= -2
    after = kernel_run(data)
    np.testing.assert_array_equal(after.grid_force[0], 0)
    np.testing.assert_array_equal(after.stress[0], before.stress[0])
    np.testing.assert_array_equal(after.velocity_gradient[:3], before.velocity_gradient[:3])
    np.testing.assert_array_equal(after.grid_force[4:], before.grid_force[4:])
    assert np.all(np.any(before.grid_force[:4] != after.grid_force[:4], axis=(1, 2)))
