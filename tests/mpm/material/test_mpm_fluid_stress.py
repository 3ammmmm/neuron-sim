"""Exact binary fixtures for the compressible MPM fluid reference.

The kernel cases compare physical batches of both NKI execution paths to the reference.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.material.mpm_fluid_stress.reference import mpm_fluid_stress
from neuron_sim.mpm.material.mpm_fluid_stress.reference import mpm_fluid_stress as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, environments=1, particles=1):
    shape = (environments, particles)
    gradients = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=dtype)
    return dict(mass=np.ones(shape, dtype), reference_volume=np.full(shape, 2, dtype),
                volume_ratio=np.ones(shape, dtype), grid_velocity=np.zeros((environments, 4, 3), dtype),
                node_index=np.broadcast_to(np.arange(4, dtype=np.int32), (*shape, 4)).copy(),
                weight_gradient=np.broadcast_to(gradients, (*shape, 4, 3)).copy(),
                dt=np.full(environments, 1/8, dtype), bulk_modulus=np.full(shape, 8, dtype),
                viscosity=np.full(shape, 0.5, dtype), particle_valid=np.ones(shape, bool),
                neighbor_valid=np.ones((*shape, 4), bool))


def scalar_reference(data):
    shape = data['mass'].shape
    flow = np.zeros((*shape, 3, 3))
    ratio = data['volume_ratio'].astype(np.float64)
    volume = np.zeros(shape)
    pressure = np.zeros(shape)
    stress = np.zeros_like(flow)
    force = np.zeros(data['grid_velocity'].shape)
    for env, particle in np.ndindex(shape):
        key = env, particle
        if not data['particle_valid'][key] or not data['mass'][key]:
            continue
        slots = []
        for slot, enabled in enumerate(data['neighbor_valid'][key]):
            grad = data['weight_gradient'][key][slot].tolist()
            if not enabled or not any(grad):
                continue
            node = data['node_index'][key][slot]
            slots.append((node, grad))
            for row, speed in enumerate(data['grid_velocity'][env, node].tolist()):
                for col, slope in enumerate(grad):
                    flow[key][row, col] += speed * slope
        divergence = sum(flow[key][axis, axis] for axis in range(3))
        ratio[key] += float(data['dt'][env]) * ratio[key] * divergence
        volume[key] = float(data['reference_volume'][key]) * ratio[key]
        pressure[key] = float(data['bulk_modulus'][key]) * (1 - ratio[key])
        for row, col in np.ndindex(3, 3):
            rate = (flow[key][row, col] + flow[key][col, row]) / 2
            component = 2 * float(data['viscosity'][key]) * rate
            if row == col:
                component -= pressure[key]
            stress[key][row, col] = component
            for node, grad in slots:
                force[env, node, row] -= volume[key] * component * grad[col]
    return flow, ratio, volume, pressure, stress, force, np.zeros(shape, bool)


def check(data):
    expected = scalar_reference(data)
    actual = mpm_fluid_stress(**data)
    for value, target in zip(actual, expected, strict=True):
        assert value.dtype == (bool if target.dtype == bool else data['mass'].dtype)
        np.testing.assert_array_equal(value, target)
    np.testing.assert_array_equal(actual[5].sum(axis=1), 0)
    return actual


@pytest.mark.parametrize('rate', [-1, 0, 1])
def test_uniform_dilation(dtype, rate):
    data = scene(dtype)
    data['grid_velocity'][0, 1:] = rate * np.eye(3)
    _, ratio, volume, pressure, stress, force, _ = check(data)
    assert ratio.item() == 1 + 3 * rate / 8
    assert pressure.item() == -3 * rate
    np.testing.assert_array_equal(stress[0, 0], 4 * rate * np.eye(3))
    assert force[0, 1, 0] == -4 * rate * volume.item()


@pytest.mark.parametrize('viscosity', [0, 0.5, 2])
def test_shear_power(dtype, viscosity):
    data = scene(dtype)
    data['viscosity'].fill(viscosity)
    data['grid_velocity'][0, 2, 0] = 3
    flow, ratio, _, pressure, stress, force, _ = check(data)
    assert flow[0, 0, 0, 1] == 3 and flow[0, 0, 1, 0] == 0
    assert ratio.item() == 1 and pressure.item() == 0
    assert stress[0, 0, 0, 1] == stress[0, 0, 1, 0] == 3 * viscosity
    assert (force * data['grid_velocity']).sum() == -18 * viscosity


def test_pure_shear_zero_step(dtype):
    data = scene(dtype)
    data.update(dt=0, viscosity=2, bulk_modulus=8, reference_volume=2)
    data['grid_velocity'][0, 1, 1] = 1
    data['grid_velocity'][0, 2, 0] = 1
    _, ratio, _, pressure, stress, force, abnormal = mpm_fluid_stress(**data)
    assert not abnormal.any() and ratio.item() == 1 and pressure.item() == 0
    np.testing.assert_array_equal(stress[0, 0], [[0, 4, 0], [4, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(force[0], [[8, 8, 0], [0, -8, 0], [-8, 0, 0], [0, 0, 0]])


def test_rigid_motion(dtype):
    data = scene(dtype)
    data['grid_velocity'][:] = [4, -2, 1]
    data['grid_velocity'][0, 1:] += [[0, 2, 1], [-2, 0, 3], [-1, -3, 0]]
    flow, ratio, _, _, stress, force, _ = check(data)
    assert flow.any() and ratio.item() == 1
    assert not stress.any() and not force.any()


def test_two_frames(dtype):
    data = scene(dtype)
    data['grid_velocity'][0, 1, 0] = -2
    data['volume_ratio'] = check(data)[1]
    data['grid_velocity'][0, 1, 0] = 4
    _, ratio, volume, pressure, *_ = check(data)
    assert (ratio.item(), volume.item(), pressure.item()) == (9/8, 9/4, -1)


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_shared_nodes(dtype, environments):
    data = scene(dtype, environments, 4)
    rng = np.random.default_rng(12012)
    data['grid_velocity'][:] = rng.integers(-4, 5, data['grid_velocity'].shape) / 4
    data['node_index'][:, 1] = [2, 1, 0, 3]
    data['node_index'][:, 2] = [1, 3, 3, 2]
    data['weight_gradient'][:, 3] *= 0.5
    data['dt'][:] = (np.arange(environments) + 1) % 3 / 16
    data['volume_ratio'][:] = [1, 0.5, 1.25, 1.5]
    data['reference_volume'][:] = [2, 0.25, 1, 0.5]
    data['bulk_modulus'][:] = [4, 8, 2, 0]
    data['viscosity'][:] = [0.25, 1, 0, 2]
    data['mass'][:] = [1, 5, 2, 4]
    check(data)


def test_empty_batch(dtype):
    check(scene(dtype, 7, 0))


def test_padding(dtype):
    data = scene(dtype, particles=4)
    data['volume_ratio'].fill(0.5)
    data['mass'][0, 1] = 0
    data['particle_valid'][0, 2] = False
    data['node_index'][0, 1:] = -1
    data['neighbor_valid'][0, 3, :2] = False
    data['weight_gradient'][0, 3, :2] = np.nan
    data['weight_gradient'][0, 3, 2:] = 0
    check(data)


@pytest.mark.parametrize('field,bad', [('mass', -1), ('reference_volume', 0), ('volume_ratio', np.nan),
                                       ('volume_ratio', -1), ('viscosity', -1), ('bulk_modulus', np.inf)])
def test_bad_material_is_local(dtype, field, bad):
    data = scene(dtype, particles=2)
    data['volume_ratio'].fill(0.5)
    data[field][0, 1] = bad
    data['node_index'][0, 1] = -1
    with np.errstate(all='raise'):
        _, ratio, volume, pressure, stress, force, abnormal = mpm_fluid_stress(**data)
    np.testing.assert_array_equal(abnormal, [[False, True]])
    np.testing.assert_array_equal(ratio, data['volume_ratio'])
    np.testing.assert_array_equal(volume, [[1, 0]])
    np.testing.assert_array_equal(pressure, [[4, 0]])
    assert not stress[0, 1].any()
    np.testing.assert_array_equal(force[0], 4 * data['weight_gradient'][0, 0])


@pytest.mark.parametrize('speed', [-8, -10, np.nan, np.inf])
def test_failed_update(dtype, speed):
    data = scene(dtype)
    data['grid_velocity'][0, 1, 0] = speed
    with np.errstate(all='raise'):
        flow, ratio, volume, pressure, stress, force, abnormal = mpm_fluid_stress(**data)
    assert abnormal.item() and ratio.item() == 1
    assert not any(value.any() for value in (flow, volume, pressure, stress, force))


@pytest.mark.parametrize('node', [-1, 4])
def test_index_bounds(dtype, node):
    data = scene(dtype)
    data['node_index'][0, 0, 3] = node
    with pytest.raises(IndexError, match='active node'):
        mpm_fluid_stress(**data)


def inputs(case, nenv):
    rng = np.random.default_rng(112 + nenv)
    shape = (nenv, 3)
    index = rng.integers(0, 4, (*shape, 3), dtype=np.int32)
    index[:, :, 0] = 0
    index[:, 1, 1] = 0
    gradient = rng.uniform(-.4, .4, (*index.shape, 3)).astype(np.float32)
    gradient[:, :, 2] = -gradient[:, :, :2].sum(axis=2)
    data = SimpleNamespace(nenv=nenv, mass=np.ones(shape, np.float32),
                           reference_volume=rng.uniform(.1, 1, shape).astype(np.float32),
                           volume_ratio=rng.uniform(.8, 1.2, shape).astype(np.float32),
                           grid_velocity=rng.uniform(-1, 1, (nenv, 4, 3)).astype(np.float32),
                           node_index=index, weight_gradient=gradient, dt=np.linspace(.01, .2, nenv, dtype=np.float32),
                           bulk_modulus=rng.uniform(1, 8, shape).astype(np.float32),
                           viscosity=rng.uniform(0, 2, shape).astype(np.float32),
                           particle_valid=np.ones(shape, bool), neighbor_valid=np.ones(index.shape, bool))
    if case == 'balanced':
        data.node_index = np.broadcast_to(np.arange(4, dtype=np.int32), (*shape, 4))
        data.neighbor_valid = np.ones_like(data.node_index, bool)
        slopes = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
        data.weight_gradient = np.broadcast_to(slopes, (*shape, 4, 3))
        data.grid_velocity.fill(0)
        data.volume_ratio.fill(.5)
        data.bulk_modulus.fill(8)
        data.reference_volume.fill(2)
    elif case == 'mixed':
        index[:] = [0, 1, 2]
        gradient[:] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        data.grid_velocity[:] = 0
        data.grid_velocity[::2, 1, 0] = 2
        data.grid_velocity[1::2, :3] = np.eye(3) * .5
        data.volume_ratio.fill(1)
        data.viscosity.fill(.5)
    elif case == 'empty':
        data.mass[:, :2] = 0
        data.particle_valid[:, 2] = False
        data.volume_ratio[0] = [np.nan, -np.inf, np.inf]
        index.fill(-1)
        gradient.fill(np.nan)
    elif case == 'masked':
        data.neighbor_valid[:, :, 1] = False
        gradient[:, :, 1] = np.inf
        gradient[:, :, 2] = -0.
        index[:, :, 1:] = [-9, 999]
        data.particle_valid[::2, 1] = False
        data.mass[1::2, 2] = 0
    elif case == 'isolated':
        data.neighbor_valid.fill(False)
        index.fill(-1)
    elif case == 'static':
        data.dt.fill(0)
    elif case == 'inviscid':
        data.viscosity.fill(0)
    elif case == 'viscous':
        data.bulk_modulus.fill(0)
    elif case == 'materials':
        data.mass[0] = [np.nan, np.inf, -1]
        data.volume_ratio[1] = [0, -1, np.nan]
        data.reference_volume[2] = [-np.inf, -1, 0]
        data.bulk_modulus[3, :2] = [-1, np.inf]
        data.viscosity[4, :2] = [-1, np.nan]
        data.dt[5:] = [-1, np.nan]
        index[0] = -1
    elif case == 'nonfinite':
        data.grid_velocity[1, 0, 1] = np.inf
        gradient[2, 1, 0, 2] = np.nan
        data.grid_velocity[3, 0, 0] = np.nan
        data.neighbor_valid[3, 0] = False
    elif case == 'collapse':
        data.dt.fill(1)
        gradient[:, 0] = 0
        gradient[:, 0, 0, 0] = 1
        data.grid_velocity[:, 0, 0] = -2
    elif case == 'overflow':
        data.volume_ratio[0, 0] = 3
        data.bulk_modulus[0, 0] = np.finfo(np.float32).max
        data.volume_ratio[1, 1] = 4
        data.reference_volume[1, 1] = np.finfo(np.float32).max
    return data


def launch(kernel, data, level, folder):
    from tests.support import kernel_contract_checks as _testing

    batches = []
    for batch, args in enumerate(kernel.batches(data)):
        if level == 'level1':
            with _testing.simulator_only(), np.errstate(invalid='ignore', over='ignore'):
                outputs = kernel.simulate_batch(*args)
        else:
            from tests.support.compiled import compile_trn2, instruction_counts

            path = folder / str(batch)
            path.mkdir(parents=True)
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(path), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            stats = instruction_counts(path)
            assert stats['GATHER'] == 3 * kernel.G
        assert len(outputs) == 7
        batches.append(outputs)
    return [np.concatenate(parts) for parts in zip(*batches, strict=True)]


def compare(kernel, actual, expected, nenv):
    results = []
    batch_size = 128 * kernel.G
    batches = (nenv + batch_size - 1) // batch_size
    for name, raw, target in zip(kernel.writes, actual, expected, strict=True):
        assert raw.dtype == (np.int32 if target.dtype == bool else np.float32)
        assert raw.shape[:2] == (batches * 128, kernel.G)
        physical = raw.reshape(-1, *target.shape[1:])
        output, padding = physical[:nenv], physical[nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(output[0], padding.shape), strict=True)
        if target.dtype == bool:
            np.testing.assert_array_equal(output, target.astype(np.int32), strict=True)
        else:
            for classify in (np.isnan, np.isposinf, np.isneginf):
                np.testing.assert_array_equal(classify(output), classify(target))
            finite = np.isfinite(target)
            ratio = np.zeros(target.shape)
            ratio[finite] = abs(output[finite].astype(float) - target[finite]) / (abs(target[finite].astype(float)) + 1)
            worst = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio[worst] <= 16 * np.finfo(np.float32).eps, (name, worst, ratio[worst])
            np.testing.assert_array_equal(output[target == 0], target[target == 0])
        results.append(output)
    return results


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['level1', pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv', [
    ('shared', 1), ('mixed', 7), ('tail', 129), ('empty', 7), ('masked', 7), ('isolated', 1),
    ('static', 7), ('inviscid', 7), ('viscous', 7), ('materials', 7), ('nonfinite', 7), ('collapse', 7),
    ('overflow', 7), ('frames', 7), ('balanced', 1),
])
def test_fluid(level, case, nenv, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.material.mpm_fluid_stress import kernel as mpm_fluid_stress

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    data = inputs(case, nenv)
    kernel = mpm_fluid_stress.build(G=2 if case == 'masked' else 1, nnode=4, nparticle=3,
                                    nneighbor=data.node_index.shape[-1])
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions['DMA'] == 18
    old = data.volume_ratio
    for frame in range(2 if case == 'frames' else 1):
        fields = {name: getattr(data, name) for name in kernel.reads}
        fields['volume_ratio'] = old
        expected = reference(**fields)
        actual = launch(kernel, data, level, tmp_path / str(frame))
        results = compare(kernel, actual, expected, nenv)
        unchanged = ~data.particle_valid | (data.mass == 0) | expected[-1]
        np.testing.assert_array_equal(results[1][unchanged], old[unchanged])
        if case == 'balanced':
            np.testing.assert_array_equal(results[5], 12 * data.weight_gradient[:, 0], strict=True)
        if case == 'mixed':
            np.testing.assert_array_equal(results[4][::2, :, 0, 1], 1.)
            np.testing.assert_array_equal(results[1][1::2], np.broadcast_to(1 + 1.5 * data.dt[1::2, None], (3, 3)))
        if case == 'frames' and not frame:
            old = expected[1]
            data.volume_ratio = results[1]
            data.bulk_modulus *= 1.75
            data.viscosity *= .25
            data.reference_volume *= .875
            data.dt *= .5
            data.grid_velocity *= -1
