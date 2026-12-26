"""Independent endpoint work and thermal balance checks for physical viscosity.

Compare physical NKI and compiled trn2 batches with the reference energy account.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from neuron_sim.sph.transport.sph_compression_loss.reference import sph_compression_loss
from neuron_sim.sph.core.sph_variable_viscosity.reference import sph_variable_viscosity
from neuron_sim.sph.core.sph_viscosity.reference import sph_viscosity
from neuron_sim.sph.transport.sph_viscous_heat.reference import sph_viscous_heat
from neuron_sim.sph.transport.sph_viscous_heat.reference import sph_viscous_heat as reference

CASES = [('single', 1), ('shared', 7), ('unequal', 5), ('zero', 3), ('translation', 7),
         ('disabled', 4), ('repeated', 2), ('tail', 129), ('invalid', 9), ('stationary', 1),
         ('chain', 11), ('equal', 3), ('zero_step', 7), ('orthogonal', 1), ('sparse', 17), ('mixed', 5)]


@pytest.fixture(params=[np.float64, np.float32])
def case(request):
    dtype = request.param
    return dict(vel=np.array([[[2, 1, -1], [3, -1, 1]]], dtype),
                pair_force=np.array([[[[2, -4, 4], [-2, 4, -4]]]], dtype),
                temperature=np.array([[10, 30]], dtype), heat_capacity=np.array([[2, 6]], dtype),
                dt=0.5, valid=np.ones((1, 2), bool), pair=np.array([[[0, 1]]]), pair_valid=np.ones((1, 1), bool))


def check(actual, expected, dtype):
    for name, target in expected.items():
        value = actual[name]
        target = np.asarray(target, float)
        assert value.dtype == dtype and value.shape == target.shape
        if dtype == np.float64:
            np.testing.assert_array_equal(value, target, err_msg=name)
        else:
            ratio = abs(value.astype(float) - target) / (16 * np.finfo(np.float32).eps * (abs(target) + 1))
            assert np.all(ratio <= 1), name
            np.testing.assert_array_equal(value[target == 0], 0)


def test_two_endpoint_work(case):
    """Endpoint powers are -4 and -14 W, so half a second yields 9 J."""
    result = sph_viscous_heat(**case)
    check(result, dict(pair_power=[[18]], pair_heat=[[[2.25, 6.75]]], internal_energy_change=[[2.25, 6.75]],
                       temperature=[[11.125, 31.125]]), case['vel'].dtype)
    np.testing.assert_array_equal(case['temperature'], [[10, 30]])
    rise = result['temperature'] - case['temperature']
    np.testing.assert_array_equal((rise * case['heat_capacity']).sum(axis=1), [9])


def test_translation_and_reversal(case):
    original = sph_viscous_heat(**case)
    case['vel'] += [1048576, -1048576, 524288]
    case['pair'] = case['pair'][..., ::-1]
    case['pair_force'] = case['pair_force'][:, :, ::-1]
    shifted = sph_viscous_heat(**case)
    for name, value in original.items():
        np.testing.assert_array_equal(shifted[name], value[..., ::-1] if name == 'pair_heat' else value)


@pytest.mark.parametrize('speed,mu', [([1, 0, 0], 1), ([-1, 0, 0], 1), ([0, 1, 0], 1),
                                      ([0, 0, 0], 1), ([-1, 0, 0], 0)])
def test_physical_not_compression(case, speed, mu):
    dtype = case['vel'].dtype
    case['vel'][0] = [[0, 0, 0], speed]
    common = dict(pos=np.array([[[0, 0, 0], [0.5, 0, 0]]], dtype), mass=np.ones((1, 2), dtype),
                  density=np.ones((1, 2), dtype), smoothing_length=1.,
                  **{key: case[key] for key in ('vel', 'valid', 'pair', 'pair_valid')})
    artificial = sph_compression_loss(**common, sound_speed=2.)
    assert bool(artificial['pair_power'][0, 0] > 0) == (speed[0] < 0)
    case['pair_force'] = sph_viscosity(**common, viscosity=mu)[1]
    power = mu * (45 / math.pi) * 0.5 * sum(component**2 for component in speed)
    heat = [[power / 8, 3 * power / 8]]
    expected = dict(pair_power=[[power]], pair_heat=[heat], internal_energy_change=heat,
                    temperature=[[10 + power / 16, 30 + power / 16]])
    check(sph_viscous_heat(**case), expected, dtype)
    material = sph_variable_viscosity(**common, viscosity=[[0, 2 * mu]], shear_slope=0.,
                                      viscosity_min=0., viscosity_max=3., dt=case['dt'])
    case['pair_force'] = material['pair_force']
    check(sph_viscous_heat(**case), expected, dtype)


def test_shared_center_and_repeated_slot(case):
    dtype = case['vel'].dtype
    case.update(vel=np.array([[[0, 0, 0], [2, 0, 0], [0, 4, 0]]], dtype),
                temperature=np.array([[1, 2, 3]], dtype), heat_capacity=np.array([[2, 2, 6]], dtype),
                pair=np.array([[[0, 1], [2, 0], [0, 1], [-1, 200]]]), valid=np.ones((1, 3), bool),
                pair_valid=[[True, True, True, False]])
    first = np.array([[[2, 0, 0], [0, -4, 0], [2, 0, 0], [np.nan, 0, 0]]], dtype)
    case['pair_force'] = np.stack((first, -first), axis=2)
    result = sph_viscous_heat(**case)
    check(result, dict(pair_power=[[4, 16, 4, 0]], pair_heat=[[[1, 1], [6, 2], [1, 1], [0, 0]]],
                       internal_energy_change=[[4, 2, 6]], temperature=[[3, 3, 4]]), dtype)
    np.testing.assert_array_equal(result['internal_energy_change'].sum(axis=1), [12])
    case['heat_capacity'][0, 2] = 0
    isolated = sph_viscous_heat(**case)
    np.testing.assert_array_equal(isolated['pair_power'], [[4, 0, 4, 0]])
    np.testing.assert_array_equal(isolated['temperature'], [[2, 3, 3]])


@pytest.mark.parametrize('field,bad', [('vel', np.inf), ('temperature', np.nan), ('heat_capacity', 0),
                                       ('heat_capacity', -1), ('heat_capacity', np.inf), ('valid', False),
                                       ('pair_force', np.nan)])
def test_bad_environment_is_local(case, field, bad):
    for name, value in case.items():
        if name != 'dt':
            case[name] = np.repeat(value, 3, axis=0)
    case[field][1].flat[-1] = bad
    with np.errstate(all='raise'):
        result = sph_viscous_heat(**case)
    np.testing.assert_array_equal(result['pair_power'], [[18], [0], [18]])
    np.testing.assert_array_equal(result['pair_heat'][1], 0)
    np.testing.assert_array_equal(result['internal_energy_change'][1], 0)
    np.testing.assert_array_equal(result['temperature'][1], case['temperature'][1])
    np.testing.assert_array_equal(result['temperature'][[0, 2]], [[11.125, 31.125]] * 2)


@pytest.mark.parametrize('empty', [True, False])
def test_no_heat(case, empty):
    if empty:
        for name in ('pair', 'pair_force', 'pair_valid'):
            case[name] = case[name][:, :0]
    else:
        case['dt'] = 0
    result = sph_viscous_heat(**case)
    np.testing.assert_array_equal(result['pair_power'], np.empty((1, 0)) if empty else [[18]])
    np.testing.assert_array_equal(result['pair_heat'], 0)
    np.testing.assert_array_equal(result['internal_energy_change'], 0)
    np.testing.assert_array_equal(result['temperature'], case['temperature'])


def test_neighbor_batch(case):
    dtype = case['vel'].dtype
    rng = np.random.default_rng(40)
    shape = (129, 8)
    pos = rng.random((*shape, 3)).astype(dtype)
    valid = rng.random(shape) > 0.1
    neighbors = sph_cell_neighbors(pos, valid, [0, 0, 0], 0.5, 0.75, 28)
    vel = rng.integers(-16, 17, pos.shape).astype(dtype) / 4
    capacity = rng.uniform(0.5, 8, shape).astype(dtype)
    temp = rng.uniform(1, 20, shape).astype(dtype)
    step = rng.uniform(0.01, 0.25, len(pos)).astype(dtype)
    forces = np.zeros((*neighbors.pair.shape, 3), dtype)
    power = np.zeros(neighbors.pair_valid.shape)
    heat = np.zeros(neighbors.pair.shape)
    energy = np.zeros(shape)
    for env, slot in zip(*np.nonzero(neighbors.pair_valid), strict=True):
        left, right = neighbors.pair[env, slot]
        force = (vel[env, right] - vel[env, left]) / 2
        forces[env, slot] = [force, -force]
        work = 0.
        for end, particle in enumerate((left, right)):
            work += sum(float(component) * float(speed) for component, speed in
                        zip(forces[env, slot, end], vel[env, particle], strict=True))
        power[env, slot] = -work
        total = float(capacity[env, left]) + float(capacity[env, right])
        for end, particle in enumerate((left, right)):
            share = float(capacity[env, particle]) / total
            heat[env, slot, end] = -work * float(step[env]) * share
            energy[env, particle] += heat[env, slot, end]
    result = sph_viscous_heat(vel, forces, temp, capacity, step, valid, neighbors.pair, neighbors.pair_valid)
    check(result, dict(pair_power=power, pair_heat=heat, internal_energy_change=energy,
                       temperature=temp + energy / capacity), dtype)
    np.testing.assert_array_equal(result['temperature'][energy == 0], temp[energy == 0])
    recovered = result['internal_energy_change'].sum(axis=1, dtype=float)
    lost = power.sum(axis=1) * step
    ratio = abs(recovered - lost) / (16 * np.finfo(dtype).eps * (lost + 1))
    assert np.all(ratio <= 1)


@pytest.mark.parametrize('field,value', [('dt', -1), ('dt', np.nan), ('dt', [1, 2]), ('pair', [[[0, 0]]]),
                                         ('pair', [[[-1, 1]]]), ('pair', [[[0, 2]]]), ('pair', [[[0., 1.]]]),
                                         ('heat_capacity', [1, 2]), ('pair_force', [[[1, 2, 3]]])])
def test_invalid_input(case, field, value):
    case[field] = value
    with pytest.raises(ValueError):
        sph_viscous_heat(**case)


@pytest.mark.parametrize('endpoint', [1, slice(None)])
def test_reject_unbalanced_or_driving_force(case, endpoint):
    case['pair_force'][:, :, endpoint] *= -1
    with pytest.raises(ValueError):
        sph_viscous_heat(**case)


def _case(kind, nenv):
    rng = np.random.default_rng(140 + nenv)
    particles = 2 if kind == 'single' else 5
    edges = [[1, 0]] if kind == 'single' else [[0, 1], [2, 0], [3, 0], [1, 3]]
    pair = np.tile(np.array(edges, np.int32), (nenv, 1, 1))
    if kind == 'repeated':
        pair[:, 1:3] = [[1, 0], [0, 1]]
    if kind == 'chain':
        pair[:] = [[0, 1], [1, 2], [2, 3], [3, 4]]
    if kind == 'tail':
        pair = (pair + np.arange(nenv)[:, None, None]) % particles
    vel = rng.integers(-16, 17, (nenv, particles, 3)).astype(np.float32) / 4
    if kind == 'stationary':
        vel[:] = [3, -1, 5]
    relative = vel[np.arange(nenv)[:, None], pair[:, :, 1]] - vel[np.arange(nenv)[:, None], pair[:, :, 0]]
    first = relative * rng.uniform(.1, 3., relative.shape).astype(np.float32)
    if kind == 'zero':
        first.fill(0)
    if kind in ('orthogonal', 'mixed'):
        first = np.stack((-relative[..., 1], relative[..., 0], np.zeros_like(relative[..., 2])), axis=-1)
        if kind == 'mixed':
            first += relative / 4
    if kind == 'translation':
        vel += [4096, -1024, 2048]
    force = np.stack((first, -first), axis=2)
    temperature = rng.uniform(1, 30, (nenv, particles)).astype(np.float32)
    capacity = rng.uniform(.5, 5, temperature.shape).astype(np.float32)
    if kind == 'unequal':
        capacity[:] = [.125, 1, 11, 100, 2]
    if kind == 'equal':
        capacity.fill(2.)
    valid = np.ones_like(temperature, bool)
    enabled = np.ones(pair.shape[:2], bool)
    if kind == 'sparse':
        enabled[:] = False
        enabled[np.arange(nenv), np.arange(nenv) % len(edges)] = True
    if kind == 'disabled':
        enabled[:, 1::2] = False
        enabled[0] = False
        pair[~enabled] = [-1, 999]
        force[~enabled] = [np.nan, np.inf, -np.inf]
    if kind == 'invalid':
        valid[0, 0] = False
        temperature[1, 3] = np.nan
        capacity[2:5, 1] = [0, -1, np.inf]
        vel[5, 2, 1] = -np.inf
        force[6, 1, 1, 2] = np.nan
        temperature[7, 1] = np.inf
        force[8, 2, 0, 1] = np.inf
    dt = np.linspace(.03, .7, nenv, dtype=np.float32)
    if kind == 'zero_step':
        dt.fill(0.)
    if kind == 'tail':
        dt[127] = 0
        enabled[::3, 2] = False
    return dict(vel=vel, pair_force=force, temperature=temperature, heat_capacity=capacity,
                dt=dt, valid=valid, pair=pair, pair_valid=enabled)


def _check(actual, expected):
    assert actual.keys() == expected.keys()
    for name, target in expected.items():
        value = actual[name]
        assert value.dtype == target.dtype == np.float32 and value.shape == target.shape
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        fixed = expected['internal_energy_change'] == 0 if name == 'temperature' else target == 0
        np.testing.assert_array_equal(value[fixed].view(np.uint32), target[fixed].view(np.uint32))
        ratio = np.zeros(target.shape, np.float64)
        truth = target[finite].astype(np.float64)
        ratio[finite] = np.abs(value[finite] - truth) / ((np.abs(truth) + 1) * 16 * np.finfo(np.float32).eps)
        assert ratio.max() <= 1, name


@pytest.mark.simulator
@pytest.mark.parametrize('kind,nenv', CASES)
def test_nki(kind, nenv):
    from neuron_sim.sph.transport.sph_viscous_heat import kernel as sph_viscous_heat

    case = _case(kind, nenv)
    if kind == 'single':
        case['dt'] = .125
    _check(sph_viscous_heat.run(**case), reference(**case))


@pytest.mark.compiled
@pytest.mark.parametrize('kind,nenv', CASES)
def test_trn2(kind, nenv, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.transport.sph_viscous_heat import kernel as sph_viscous_heat
    from tests.support import compiled

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled.fresh()
    case = _case(kind, nenv)
    kernel = sph_viscous_heat.build(case['vel'].shape[1], case['pair'].shape[1])
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    data = SimpleNamespace(nenv=nenv, **case)
    batches = []
    for batch, args in enumerate(kernel.batches(data)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = compiler.instruction_counts(folder)
        assert stats['COPY_PREDICATED'] > 0
        batches.append(outputs)
    assert len(batches) == (nenv + 127) // 128
    actual = {}
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        values = np.concatenate(parts)[:nenv, 0]
        actual[name] = values if name == 'pair_heat' else values.squeeze(-1)
    _check(actual, reference(**case))


@pytest.mark.simulator
@pytest.mark.parametrize('defect', ['nonopposite', 'supply', 'self'])
def test_nki_rejects_invalid_pair(defect):
    from neuron_sim.sph.transport.sph_viscous_heat import kernel as sph_viscous_heat

    case = _case('shared', 3)
    if defect == 'nonopposite':
        case['pair_force'][1, 1, 1] += 1
    elif defect == 'supply':
        case['pair_force'][1, 1] *= -1
    else:
        case['pair'][1, 1] = [2, 2]
    with pytest.raises(ValueError):
        sph_viscous_heat.run(**case)
