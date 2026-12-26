"""Scalar pair reference and energy budgets for SPH thermal transport.

The kernel cases exercise the same thermal frames in NKI and compiled trn2 simulation.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from neuron_sim.sph.transport.sph_heat_transport.reference import sph_heat_transport
from neuron_sim.sph.transport.sph_heat_transport.reference import sph_heat_transport as reference
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def case(request):
    dtype = request.param
    return dict(pos=np.array([[[0, 0, 0], [1, 0, 0], [0, .5, 0], [0, 0, .75]]], dtype),
                mass=np.array([[1, 3, 2, 1]], dtype), density=np.array([[2, 2, 4, 1]], dtype),
                temperature=np.array([[10, 30, 8, 21]], dtype), conductivity=np.array([[1, 3, 2, .5]], dtype),
                heat_capacity=np.array([[2, 4, 3, 1]], dtype), smoothing_length=2., dt=.125,
                valid=np.ones((1, 4), bool), fixed=np.zeros((1, 4), bool), boundary_heat_rate=np.zeros((1, 4), dtype),
                pair=np.array([[[0, 1], [2, 0], [1, 2], [0, 3], [-1, 99]]]),
                pair_valid=np.array([[True, True, True, True, False]]))


def scalar(pos, mass, density, temperature, conductivity, heat_capacity, smoothing_length,
           dt, valid, pair, pair_valid, fixed, boundary_heat_rate):
    radius = float(smoothing_length)
    power = np.zeros(pair.shape)
    net = np.zeros(valid.shape)
    magnitude = np.zeros_like(net)
    reservoir = np.zeros_like(net)
    updated = temperature.astype(float)
    for env, step in enumerate(np.broadcast_to(dt, (len(pos),))):
        volume = {}
        for particle, enabled in enumerate(valid[env]):
            index = env, particle
            values = (*pos[index], mass[index], density[index], temperature[index], conductivity[index],
                      heat_capacity[index], boundary_heat_rate[index])
            if not enabled or not all(map(math.isfinite, values)):
                continue
            if min(mass[index], density[index], heat_capacity[index]) > 0 and conductivity[index] >= 0:
                volume[particle] = float(mass[index]) / float(density[index])
        for slot, (first, second) in enumerate(pair[env]):
            if not pair_valid[env, slot] or first not in volume or second not in volume:
                continue
            delta = pos[env, first].astype(float) - pos[env, second].astype(float)
            distance = math.sqrt(sum(component * component for component in delta))
            kernel = 45 / math.pi / radius**6 * max(0., radius - distance)
            for side, target, source in ((0, first, second), (1, second, first)):
                local = float(conductivity[env, target])
                other = float(conductivity[env, source])
                if not local or not other:
                    continue
                mean = 2 * local * other / (local + other)
                difference = updated[env, source] - updated[env, target]
                term = mean * (volume[target] * volume[source]) * kernel * difference
                power[env, slot, side] = term
                net[env, target] += term
                magnitude[env, target] += abs(term)
        for particle in volume:
            index = env, particle
            net[index] += boundary_heat_rate[index]
            magnitude[index] += abs(boundary_heat_rate[index])
            energy = float(step) * net[index]
            if fixed[index]:
                reservoir[index] = energy
            else:
                updated[index] += energy / heat_capacity[index]
    return dict(pair_heat_rate=power, heat_rate=net, temperature=updated, fixed_heat=reservoir), magnitude


def check(case):
    expected, magnitude = scalar(**case)
    before = case['temperature'].copy()
    with np.errstate(all='raise'):
        result = sph_heat_transport(**case)
    np.testing.assert_array_equal(case['temperature'], before)
    np.testing.assert_array_equal(result['temperature'][case['fixed']], before[case['fixed']])
    pairs = result['pair_heat_rate']
    np.testing.assert_array_equal(pairs[..., 0], -pairs[..., 1])
    for name, target in expected.items():
        actual = result[name]
        assert actual.shape == target.shape and actual.dtype == case['pos'].dtype
        if actual.dtype == np.float64:
            np.testing.assert_array_equal(actual, target)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(actual[~finite], target[~finite])
        scale = magnitude if name == 'heat_rate' else abs(target)
        error = abs(actual[finite].astype(float) - target[finite])
        ratio = np.max(error / (16 * np.finfo(np.float32).eps * (scale[finite] + 1)), initial=0.)
        assert ratio <= 1
    return result


def balance(case, result):
    capacity = case['heat_capacity'].astype(float)
    old = capacity * case['temperature']
    new = capacity * result['temperature']
    supplied = np.asarray(case['dt'], float).reshape(-1, 1) * case['boundary_heat_rate']
    absorbed = result['fixed_heat'].astype(float)
    residual = (new - old + absorbed - supplied).sum(axis=1)
    scale = (abs(old) + abs(new) + abs(absorbed) + abs(supplied)).sum(axis=1)
    ratio = np.max(abs(residual) / (16 * np.finfo(case['pos'].dtype).eps * (scale + 1)))
    assert ratio <= 1


def test_two_particle_solution(case):
    case['pair_valid'][:, 1:] = False
    result = check(case)
    conductance = 1.5 * .75 * (45 / math.pi / 64)
    energy = case['dt'] * conductance * 20
    expected = np.array([10 + energy / 2, 30 - energy / 4], case['pos'].dtype)
    np.testing.assert_array_equal(result['temperature'][0, :2], expected)
    np.testing.assert_array_equal(result['temperature'][0, 2:], [8, 21])
    balance(case, result)


def test_closed_shared_and_reversed(case):
    case['pair'][0, -1] = [1, 0]
    case['pair_valid'].fill(True)
    result = check(case)
    balance(case, result)
    np.testing.assert_array_equal(result['fixed_heat'], 0)
    case['pair'] = case['pair'][..., ::-1]
    reverse = check(case)
    np.testing.assert_array_equal(reverse['heat_rate'], result['heat_rate'])
    np.testing.assert_array_equal(reverse['pair_heat_rate'], result['pair_heat_rate'][..., ::-1])


def test_fixed_reservoirs(case):
    case['fixed'][0, 1:3] = True
    case['boundary_heat_rate'][0] = [3, -1, .5, -4]
    result = check(case)
    assert result['fixed_heat'][0, 1] < 0 < result['fixed_heat'][0, 2]
    np.testing.assert_array_equal(result['fixed_heat'][~case['fixed']], 0)
    balance(case, result)


def test_insulated_path(case):
    case['conductivity'][0, :2] = 0
    case['boundary_heat_rate'][0, 0] = 4
    result = check(case)
    np.testing.assert_array_equal(result['pair_heat_rate'], 0)
    np.testing.assert_array_equal(result['temperature'], [[10.25, 30, 8, 21]])


def test_no_neighbors(case):
    case['pair'] = case['pair'][:, :0]
    case['pair_valid'] = case['pair_valid'][:, :0]
    case['boundary_heat_rate'][0] = [-2, 8, 0, 0]
    case['fixed'][0, 1] = True
    result = check(case)
    np.testing.assert_array_equal(result['temperature'], [[9.875, 30, 8, 21]])
    np.testing.assert_array_equal(result['fixed_heat'], [[0, 1, 0, 0]])


def test_support_and_coincidence(case):
    case['pos'][0, 1:] = [[0, 0, 0], [0, 2, 0], [0, 0, 3]]
    result = check(case)
    assert result['pair_heat_rate'][0, 0, 0] > 0
    np.testing.assert_array_equal(result['pair_heat_rate'][:, 1:], 0)


def test_uniform(case):
    case['temperature'].fill(15)
    result = check(case)
    np.testing.assert_array_equal(result['pair_heat_rate'], 0)
    np.testing.assert_array_equal(result['temperature'], case['temperature'])


def test_zero_step(case):
    case['dt'] = 0
    case['fixed'][0, 0] = True
    result = check(case)
    assert result['heat_rate'][0, 0] > 0
    np.testing.assert_array_equal(result['temperature'], case['temperature'])
    np.testing.assert_array_equal(result['fixed_heat'], 0)


@pytest.mark.parametrize(('field', 'value'), [('valid', False), ('mass', 0), ('density', np.inf),
                                              ('temperature', np.nan), ('heat_capacity', 0), ('conductivity', -1)])
def test_inactive_particle(case, field, value):
    case[field][0, 0] = value
    case['boundary_heat_rate'][0, 0] = 5
    result = check(case)
    np.testing.assert_array_equal(result['pair_heat_rate'][0, [0, 1, 3]], 0)
    assert result['heat_rate'][0, 0] == 0 and result['heat_rate'][0, 2] > 0
    np.testing.assert_array_equal(result['temperature'][0, 0], case['temperature'][0, 0])


def test_neighbors_129(case):
    dtype = case['pos'].dtype
    rng = np.random.default_rng(1809)
    shape = (129, 8)
    pos = rng.uniform(-1.5, 1.5, (*shape, 3)).astype(dtype)
    valid = rng.random(shape) > .1
    neighbors = sph_cell_neighbors(pos, valid, [0, 0, 0], .75, 2., 28)
    case.update(pos=pos, valid=valid, pair=neighbors.pair, pair_valid=neighbors.pair_valid,
                fixed=rng.random(shape) < .25, dt=np.arange(129, dtype=dtype) / 16384,
                boundary_heat_rate=rng.uniform(-1, 1, shape).astype(dtype) * valid)
    for name in ('mass', 'density', 'heat_capacity', 'conductivity', 'temperature'):
        case[name] = rng.uniform(.5, 2, shape).astype(dtype)
    balance(case, check(case))


@pytest.mark.parametrize('ends', [[-1, 0], [1, 4], [2, 2]])
def test_bad_enabled_slot(case, ends):
    case['pair'][0, 0] = ends
    with pytest.raises(ValueError, match='distinct local'):
        sph_heat_transport(**case)


@pytest.mark.parametrize(('name', 'value'), [('dt', -1), ('dt', np.nan), ('smoothing_length', 0),
                                             ('heat_capacity', 1), ('pair_valid', [True])])
def test_bad_inputs(case, name, value):
    with pytest.raises(ValueError):
        sph_heat_transport(**dict(case, **{name: value}))


CASES = ['exchange', 'duplicates', 'support', 'inactive', 'boundary', 'zero_step', 'uniform', 'continuous']
LIMIT = 16 * np.finfo(np.float32).eps


def _frame(case):
    nenv = {'exchange': 1, 'continuous': 129}.get(case, 7)
    rng = np.random.default_rng(118)
    shape = (nenv, 4)
    data = {name: rng.uniform(.5, 2., shape).astype(np.float32)
            for name in ('mass', 'density', 'conductivity', 'heat_capacity')}
    data.update(pos=rng.uniform(-.6, .6, (*shape, 3)).astype(np.float32), smoothing_length=2.,
                temperature=rng.uniform(3, 15, shape).astype(np.float32),
                dt=np.linspace(.01, .05, nenv, dtype=np.float32),
                pair=np.tile(np.array([[0, 1], [2, 0], [1, 2], [0, 3], [3, 1]], np.int32), (nenv, 1, 1)),
                valid=np.ones(shape, bool), pair_valid=np.ones((nenv, 5), bool), fixed=np.zeros(shape, bool),
                boundary_heat_rate=rng.uniform(-1., 1., shape).astype(np.float32))
    data['fixed'][:, 1] = True
    data['pair'][1::2] = (data['pair'][1::2] + 1) % 4
    if case == 'exchange':
        data['pair_valid'][:, 1:] = False
        data['boundary_heat_rate'].fill(0.)
        data['dt'] = .125
    elif case == 'duplicates':
        data['pair'][:, 2] = data['pair'][:, 0]
        data['pair'][:, 3] = data['pair'][:, 0, ::-1]
    elif case == 'support':
        data['pos'][:] = [[0, 0, 0], [0, 0, 0], [0, 2, 0], [0, 0, 3]]
    elif case == 'inactive':
        for env, (name, value) in enumerate([('mass', 0), ('density', np.inf), ('pos', np.nan),
                                             ('temperature', np.nan), ('heat_capacity', -1),
                                             ('conductivity', -1), ('valid', False)]):
            data[name][env, 0] = value
        data['conductivity'][:, 2] = 0
        data['boundary_heat_rate'][0, 3] = -np.inf
    elif case == 'boundary':
        data['pair_valid'].fill(False)
        data['pair'][:] = [-2147483648, 2147483647]
        data['conductivity'].fill(0.)
    elif case == 'zero_step':
        data['dt'] = 0.
    elif case == 'uniform':
        data['temperature'].fill(9.)
        data['boundary_heat_rate'].fill(0.)
    elif case == 'continuous':
        data['pair_valid'][::3, 4] = False
        data['pair'][~data['pair_valid']] = [-1, 99]
        data['pair'][-1, 0] = [3, 2]
    return data


def _compiled(data, folder):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.transport.sph_heat_transport import kernel as heat

    compiler = compiled.fresh()
    nenv, count = data['valid'].shape
    physical = SimpleNamespace(nenv=nenv, **data)
    for name in ('smoothing_length', 'dt'):
        setattr(physical, name, np.broadcast_to(data[name], (nenv,)))
    kernel = heat.build(count, data['pair'].shape[1])
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    batches = []
    for batch, args in enumerate(kernel.batches(physical)):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        size = Path(neff).stat().st_size
        stats = compiler.instruction_counts(artifacts)
        assert size and stats['COPY_PREDICATED'] > 0
        batches.append(outputs)
    assert len(batches) == (nenv + 127) // 128
    result = {}
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        values = np.concatenate(parts)[:nenv, 0]
        result[name] = values if name == 'pair_heat_rate' else values[..., 0]
    return result


def _check(data, actual, expected, step):
    power = expected['pair_heat_rate']
    magnitude = np.zeros(data['valid'].shape, np.float64)
    env, slot = np.nonzero(data['pair_valid'])
    np.add.at(magnitude, (env[:, None], data['pair'][env, slot]), np.abs(power[env, slot]))
    boundary = data['boundary_heat_rate']
    magnitude += np.where(np.isfinite(boundary), np.abs(boundary), 0.)
    assert actual.keys() == expected.keys()
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        if name != 'temperature':
            zeros = target == 0
            np.testing.assert_array_equal(value[zeros].view(np.uint32), target[zeros].view(np.uint32))
        scale = step * (1 + magnitude) if name == 'heat_rate' else 1 + np.abs(target.astype(float))
        ratio = np.zeros_like(target, dtype=float)
        ratio[finite] = np.abs(value[finite].astype(float) - target[finite]) / (LIMIT * scale[finite])
        if not ratio.size:
            continue
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, value[worst], target[worst])
    unchanged = data['fixed'] | (expected['heat_rate'] == 0) | (np.asarray(data['dt']).reshape(-1, 1) == 0)
    np.testing.assert_array_equal(actual['temperature'][unchanged].view(np.uint32),
                                  data['temperature'][unchanged].view(np.uint32))
    np.testing.assert_array_equal(actual['pair_heat_rate'][..., 0], -actual['pair_heat_rate'][..., 1])


def _exercise(case, launch):
    data = _frame(case)
    expected = reference(**data)
    actual = launch(data, 1)
    _check(data, actual, expected, 1)
    if case == 'continuous':
        data['pair'][:] = [[2, 3], [0, 2], [2, 1], [3, 1], [0, 3]]
        data['pair_valid'][:] = True
        data['pair_valid'][1::3, 1] = False
        data['pair'][-1, 3] = [1, 0]
        data['boundary_heat_rate'] *= -2
        data['conductivity'] = data['conductivity'][:, ::-1].copy()
        data['conductivity'][::4, 3] = 0
        data['temperature'] = actual['temperature']
        second = reference(**dict(data, temperature=expected['temperature']))
        _check(data, launch(data, 2), second, 2)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_level1(case):
    from neuron_sim.sph.transport.sph_heat_transport import kernel as heat
    from tests.support import kernel_contract_checks as _testing

    def simulate(data, step):
        with _testing.simulator_only():
            return heat.run(**data)

    _exercise(case, simulate)


@pytest.mark.simulator
def test_level1_empty_slots():
    from neuron_sim.sph.transport.sph_heat_transport import kernel as heat
    from tests.support import kernel_contract_checks as _testing

    data = _frame('boundary')
    for name in ('pair', 'pair_valid'):
        data[name] = data[name][:, :0]
    with _testing.simulator_only():
        actual = heat.run(**data)
    _check(data, actual, reference(**data), 1)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_level2(case, tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    _exercise(case, lambda data, step: _compiled(data, tmp_path / str(step)))
