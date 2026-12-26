"""Closed-form work and independent particle trajectories for the pressure work reference.

Compare both physical launch paths with the reference, including independent two-step states.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.core.mpm_deformation_update.reference import mpm_deformation_update
from neuron_sim.mpm.thermal.mpm_pressure_work.reference import mpm_pressure_work
from neuron_sim.mpm.thermal.mpm_pressure_work.reference import PressureWork
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_scene(dtype, environments=1):
    shape = (environments, 3)

    def field(values):
        return np.broadcast_to(np.array(values, dtype), shape).copy()

    return dict(mass=field([1, 2, 4]), volume_before=field(2), volume_after=field(1.5),
                specific_energy=field(16), specific_heat=field([2, 4, 8]), reference_volume=2,
                reference_pressure=4, reference_temperature=3, bulk_modulus=0,
                thermal_pressure_coefficient=0, particle_valid=np.ones(shape, bool),
                node_index=np.broadcast_to([1, 0, 1], (*shape, 3)).copy(), nnode=3,
                weight_gradient=np.broadcast_to(np.array([[1, 0, 1], [-1, -2, 0], [0, 2, -1]], dtype),
                                                (*shape, 3, 3)).copy(),
                neighbor_valid=np.ones((*shape, 3), bool))


@pytest.mark.parametrize('volume', [1.5, 2, 2.5])
@pytest.mark.parametrize('pressure', [-2, 0, 4])
def test_constant_pressure(dtype, volume, pressure):
    data = reference_scene(dtype)
    data['volume_after'].fill(volume)
    data['reference_pressure'] = pressure
    original = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    result = mpm_pressure_work(**data)
    for key, value in original.items():
        np.testing.assert_array_equal(data[key], value)
    work = pressure * (2 - volume)
    energy = 16 + work / np.array([[1., 2., 4.]])
    np.testing.assert_array_equal(result.volume_change, volume - 2)
    np.testing.assert_array_equal(result.work, work)
    np.testing.assert_array_equal(result.specific_energy, energy)
    np.testing.assert_array_equal(result.temperature, energy / [2, 4, 8])
    np.testing.assert_array_equal(result.pressure_before, pressure)
    np.testing.assert_array_equal(result.pressure, pressure)
    np.testing.assert_array_equal(result.energy_before, [112])
    np.testing.assert_array_equal(result.energy_after, [112 + 3 * work])
    np.testing.assert_array_equal(result.total_work, [3 * work])
    np.testing.assert_array_equal(result.residual, [0])
    np.testing.assert_array_equal(result.grid_force, 3 * volume * pressure *
                                  np.array([[[-1, -2, 0], [1, 2, 0], [0, 0, 0]]]))


def test_mixed_materials(dtype):
    data = reference_scene(dtype)
    data.update(volume_after=[[1, 2.5, 2]], reference_volume=[2, 4, 1],
                bulk_modulus=[2, 8, 4], thermal_pressure_coefficient=[1, 0, 2])
    data['neighbor_valid'][0, 1, 1] = False
    data['node_index'][0, 1, 1] = -1
    result = mpm_pressure_work(**data)
    np.testing.assert_array_equal(result.volume_change, [[-1, .5, 0]])
    np.testing.assert_array_equal(result.pressure_before, [[9, 8, -2]])
    np.testing.assert_array_equal(result.work, [[9, -4, 0]])
    np.testing.assert_array_equal(result.temperature, [[12.5, 3.5, 2]])
    np.testing.assert_array_equal(result.pressure, [[14.5, 7, -2]])
    np.testing.assert_array_equal(result.grid_force, [[[-10.5, -21, 0], [28, 56, 0], [0, 0, 0]]])
    np.testing.assert_array_equal(result.energy_after, [117])
    np.testing.assert_array_equal(result.total_work, [5])
    np.testing.assert_array_equal(result.residual, [0])


def test_isochoric_shear(dtype):
    data = reference_scene(dtype)
    velocity = np.zeros((1, 3, 3), dtype)
    velocity[0, 1, 0] = 2
    data['weight_gradient'][..., 0] = 0
    initial = np.broadcast_to(np.eye(3, dtype=dtype), (1, 3, 3, 3)).copy()
    _, deformation, ratio, _, _ = mpm_deformation_update(
        velocity, data['node_index'], data['weight_gradient'], initial, .25,
        data['particle_valid'], data['neighbor_valid'])
    np.testing.assert_array_equal(deformation[..., 0, 1], 1)
    data.update(volume_after=2 * ratio, thermal_pressure_coefficient=1, bulk_modulus=8)
    result = mpm_pressure_work(**data)
    np.testing.assert_array_equal(result.work, 0)
    np.testing.assert_array_equal(result.specific_energy, data['specific_energy'])
    np.testing.assert_array_equal(result.pressure, [[9, 5, 3]])
    np.testing.assert_array_equal(result.grid_force[0, 1], [0, 68, 0])


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_feedback(dtype, environments, record_property):
    data = reference_scene(dtype, environments)
    rng = np.random.default_rng(43)
    shape = data['mass'].shape
    data.update(bulk_modulus=2, thermal_pressure_coefficient=.5,
                mass=rng.uniform(1, 4, shape).astype(dtype),
                specific_heat=rng.uniform(2, 5, shape).astype(dtype))
    state = data['specific_energy'].astype(float)
    peak = 0
    for step in range(1, 7):
        data['volume_after'] = rng.uniform(1.5, 2.5, shape).astype(dtype)
        expected = {key: np.zeros(shape) for key in ('volume_change', 'pressure_before', 'work',
                                                     'specific_energy', 'temperature', 'pressure')}
        grid = np.zeros((environments, 3, 3))
        magnitude = np.zeros_like(grid)
        first, last, total, absolute = np.zeros((4, environments))
        for env, particle in np.ndindex(shape):
            index = (env, particle)
            mass, heat, old, new = (float(data[key][index]) for key in
                                    ('mass', 'specific_heat', 'volume_before', 'volume_after'))
            energy = state[index]
            first[env] += mass * energy
            pressure = 4.5 - old + energy / (2 * heat)
            work = pressure * (old - new)
            total[env] += work
            absolute[env] += abs(work)
            state[index] = (mass * energy + work) / mass
            last[env] += mass * state[index]
            temperature = state[index] / heat
            updated = 4.5 - new + temperature / 2
            for target, value in zip(expected.values(), (new - old, pressure, work, state[index],
                                                         temperature, updated), strict=True):
                target[index] = value
            for slot, node in enumerate(data['node_index'][index]):
                force = new * updated * data['weight_gradient'][index][slot].astype(float)
                grid[env, node] += force
                magnitude[env, node] += abs(force)
        expected.update(grid_force=grid, energy_before=first, energy_after=last,
                        total_work=total, residual=last - first - total)
        scales = dict(grid_force=magnitude, total_work=absolute, residual=first + last + abs(total))
        result = mpm_pressure_work(**data)
        assert result.valid.all() and not result.abnormal.any()
        for key, target in expected.items():
            actual = getattr(result, key)
            assert actual.dtype == dtype and actual.shape == target.shape
            bound = 16 * np.finfo(dtype).eps * (1 + scales.get(key, abs(target)))
            ratio = abs(actual.astype(float) - target) / (bound * (step if key in scales else 1))
            assert np.all(ratio <= 1), (step, key, ratio.max())
            peak = max(peak, ratio.max())
        data.update(volume_before=data['volume_after'], specific_energy=result.specific_energy)
    record_property('peak_error_ratio', float(peak))


@pytest.mark.parametrize('key', ['volume_before', 'volume_after', 'reference_volume', 'specific_heat', 'mass'])
def test_invalid_is_local(dtype, key):
    data = reference_scene(dtype, 4)
    if key == 'reference_volume':
        data[key] = data['volume_before'].copy()
    data[key][:, 0] = [0, -1, np.inf, np.nan]
    data['particle_valid'][:, 1] = False
    data['node_index'][:, :2] = -1
    with np.errstate(all='raise'):
        result = mpm_pressure_work(**data)
    np.testing.assert_array_equal(result.valid, [[False, False, True]] * 4)
    np.testing.assert_array_equal(result.abnormal[:, 0], [key != 'mass', True, True, True])
    assert not result.abnormal[:, 1:].any()
    np.testing.assert_array_equal(result.specific_energy, [[16, 16, 16.5]] * 4)
    for values in (result.work, result.volume_change, result.temperature, result.pressure_before, result.pressure):
        np.testing.assert_array_equal(values[:, :2], 0)
    np.testing.assert_array_equal(result.energy_before, 64)
    np.testing.assert_array_equal(result.energy_after, 66)
    np.testing.assert_array_equal(result.total_work, 2)
    np.testing.assert_array_equal(result.residual, 0)
    np.testing.assert_array_equal(result.grid_force[:, 1], [[6, 12, 0]] * 4)


@pytest.mark.parametrize('node', [-1, 3])
def test_slot_selection(dtype, node):
    data = reference_scene(dtype)
    data['node_index'].fill(node)
    data['neighbor_valid'][..., :2] = False
    data['weight_gradient'][..., 2, :] = 0
    result = mpm_pressure_work(**data)
    np.testing.assert_array_equal(result.grid_force, 0)
    np.testing.assert_array_equal(result.work, 2)
    data['neighbor_valid'][0, 1, 0] = True
    with pytest.raises(IndexError):
        mpm_pressure_work(**data)


def kernel_scene(case, nenv):
    rng = np.random.default_rng(143)
    shape = (nenv, 4)

    def field(low, high):
        return rng.uniform(low, high, shape).astype(np.float32)

    index = rng.integers(0, 3, (*shape, 3), dtype=np.int32)
    gradient = rng.uniform(-1, 1, (*index.shape, 3)).astype(np.float32)
    data = dict(mass=field(1, 4), volume_before=field(1.8, 2.2), volume_after=field(1.3, 1.7),
                specific_energy=field(10, 18), specific_heat=field(2, 5), reference_volume=field(1.9, 2.1),
                bulk_modulus=field(1, 3), thermal_pressure_coefficient=field(.2, .8), node_index=index,
                weight_gradient=gradient, particle_valid=np.ones(shape, bool), neighbor_valid=np.ones_like(index, bool),
                nnode=3, reference_pressure=field(2, 4), reference_temperature=field(1, 2))
    if case == 'constant':
        data['bulk_modulus'].fill(0)
        data['thermal_pressure_coefficient'].fill(0)
        data['reference_pressure'].fill(4)
        data['volume_before'].fill(2)
        data['volume_after'][:] = [1, 3, 2, 1.5]
    elif case == 'expand':
        data['volume_after'] = field(2.3, 2.7)
    elif case == 'isochoric':
        data['volume_after'] = data['volume_before'].copy()
    elif case == 'shared':
        index[:] = [1, 1, 2]
        gradient[:, :, 1] = -.875 * gradient[:, :, 0]
        data['neighbor_valid'][::2, 2, 1] = False
    elif case == 'empty':
        data['neighbor_valid'][:] = False
        gradient.fill(np.nan)
        index.fill(-1)
    elif case == 'invalid':
        data['mass'][:, 0] = [0, -1, np.nan, np.inf, -0., 0, -2]
        data['particle_valid'][:, 1] = False
        data['specific_energy'][0, 1] = np.nan
        for env, name in enumerate(('volume_before', 'volume_after', 'reference_volume', 'specific_heat',
                                    'bulk_modulus', 'reference_pressure', 'thermal_pressure_coefficient')):
            data[name][env, 2] = (0, -1, np.inf, 0, -1, np.nan, np.inf)[env]
        index[:, :3] = 99
        gradient[:, :3] = np.nan
    elif case == 'overflow':
        data['mass'][:, 0] = np.finfo(np.float32).max
        data['reference_pressure'][:, 1] = np.finfo(np.float32).max
        data['specific_heat'][:, 2] = 1e-38
    elif case == 'reverse':
        data['neighbor_valid'][::3, 0, 0] = False
        data['particle_valid'][1::3, 1] = False
        data['volume_after'][::2, 2:] = 2.5
        data['volume_after'][-1, 0] = .75
    else:
        raise ValueError(case)
    return data


def launch(program, data, level, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    nenv = len(data['mass'])
    chunks = []
    for batch, args in enumerate(program.batches(SimpleNamespace(nenv=nenv, **data))):
        if level == 'nki':
            with _testing.simulator_only():
                outputs = program.simulate_batch(*args)
        else:
            from tests.support import compiled

            compile_trn2 = compiled.namespace()['compile_trn2']
            path = folder / str(batch)
            path.mkdir(parents=True)
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (path / 'log-neuron-cc.txt').read_text()
            report = resources(path)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert report['instructions']['Vector'] and report['instructions']['DMA']
        chunks.append(outputs)
    width = 128 * program.G
    assert len(chunks) == (nenv + width - 1) // width
    result = []
    for name, parts in zip(program.writes, zip(*chunks, strict=True), strict=True):
        physical = np.concatenate(parts).reshape(-1, *parts[0].shape[2:])
        padding = physical[nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(physical[0], padding.shape), strict=True)
        values = physical[:nenv]
        if name in ('valid', 'abnormal'):
            assert values.dtype == np.int32 and np.isin(values, (0, 1)).all()
            values = values.astype(bool)
        if name != 'grid_force':
            values = values[..., 0]
        if name in ('energy_before', 'energy_after', 'total_work', 'residual'):
            values = values[:, 0]
        result.append(values)
    return PressureWork(*result)


def compare(actual, expected, data, step):
    magnitude = np.zeros_like(expected.grid_force, dtype=float)
    active = expected.valid[..., None] & data['neighbor_valid']
    env, particle, slot = np.nonzero(active)
    node = data['node_index'][env, particle, slot]
    load = data['volume_after'].astype(float) * expected.pressure
    terms = load[env, particle, None] * data['weight_gradient'][env, particle, slot]
    np.add.at(magnitude, (env, node), abs(terms))
    scales = dict(grid_force=magnitude, total_work=abs(expected.work.astype(float)).sum(1),
                  residual=abs(expected.energy_after.astype(float)) + abs(expected.energy_before)
                  + abs(expected.total_work))
    peak = (0., '', 0)
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype, name
        if ref.dtype == bool:
            np.testing.assert_array_equal(got, ref)
            continue
        if name in expected._fields[:6] and name != 'specific_energy':
            np.testing.assert_array_equal(got[~expected.valid].view(np.uint32), ref[~expected.valid].view(np.uint32))
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(got[~finite], ref[~finite])
        scale = scales.get(name, abs(ref.astype(float)))
        bound = 16 * np.finfo(np.float32).eps * (scale + 1) * (step if name in scales else 1)
        ratio = np.zeros_like(bound)
        ratio[finite] = abs(got[finite].astype(float) - ref[finite]) / bound[finite]
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, got[worst], ref[worst], ratio.max())
        peak = max(peak, (float(ratio.max()), name, int(worst[0])))


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv', [('constant', 1), ('expand', 7), ('isochoric', 7), ('shared', 7),
                                       ('empty', 1), ('invalid', 7), ('overflow', 7), ('reverse', 129)])
def test_pressure_work(case, nenv, level, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.thermal.mpm_pressure_work import kernel as device

    data = kernel_scene(case, nenv)
    reference = data.copy()
    program = device.build(nparticle=4, nneighbor=3, nnode=3, G=2 if case == 'shared' else 1)
    assert program.writes == PressureWork._fields
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    for step in range(1, 3 if case == 'reverse' else 2):
        expected = mpm_pressure_work(**reference)
        actual = launch(program, data, level, tmp_path / str(step))
        inactive = ~expected.valid
        np.testing.assert_array_equal(actual.specific_energy[inactive].view(np.uint32),
                                      data['specific_energy'][inactive].view(np.uint32))
        compare(actual, expected, reference, step)
        if case == 'constant':
            np.testing.assert_array_equal(actual.work, [[4, -4, 0, 2]])
        if case in ('isochoric', 'empty'):
            np.testing.assert_array_equal(actual.work if case == 'isochoric' else actual.grid_force, 0)
        if case == 'reverse' and step == 1:
            assert np.any(actual.specific_energy != data['specific_energy'])
            for state, result in ((data, actual), (reference, expected)):
                state['specific_energy'] = result.specific_energy
                state['volume_before'], state['volume_after'] = state['volume_after'], state['volume_before']
                state['particle_valid'] = state['particle_valid'].copy()
                state['particle_valid'][:, 1] = ~state['particle_valid'][:, 1]
        elif case == 'reverse':
            assert actual.work[-1, 0] < 0 and actual.work[0, 2] > 0


@pytest.mark.simulator
def test_nki_broadcast_and_index():
    from neuron_sim.mpm.thermal.mpm_pressure_work import kernel as device
    from tests.support import kernel_contract_checks as _testing

    data = kernel_scene('constant', 1)
    data.update(reference_pressure=4, thermal_pressure_coefficient=0, bulk_modulus=0)
    data['node_index'][0, 0, 0] = -1
    data['weight_gradient'][0, 0, 0] = 0
    with _testing.simulator_only():
        result = device.run(**data)
    for got, ref in zip(result, mpm_pressure_work(**data), strict=True):
        np.testing.assert_array_equal(got, ref, strict=True)
    data['weight_gradient'][0, 0, 0, 2] = 1
    with pytest.raises(IndexError, match='outside grid'):
        device.run(**data)
