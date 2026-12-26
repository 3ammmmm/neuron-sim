"""Independent dense temperature iteration and calorimetry for SPH heat.

The kernel cases compare every settled field at the requested sweep, not equilibrium.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from neuron_sim.sph.transport.sph_implicit_heat.reference import sph_implicit_heat
from neuron_sim.sph.transport.sph_implicit_heat.reference import sph_implicit_heat as reference
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _check(actual, expected, scale=None, rounds=1, precision=None):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    if scale is None:
        scale = abs(expected)
    bound = 16 * np.finfo(precision or actual.dtype).eps * max(1, rounds) * (scale + 1)
    ratio = abs(actual.astype(np.float64) - expected) / bound
    assert np.all(ratio <= 1), (ratio.max(), actual, expected)


def _case(dtype, count=2, environments=1):
    shape = (environments, count)
    pos = np.zeros((*shape, 3), dtype)
    pos[..., 0] = np.arange(count) * 0.5
    pair = np.stack(np.triu_indices(count, 1), axis=-1)
    return dict(pos=pos, mass=np.ones(shape, dtype), density=np.ones(shape, dtype),
                temperature=np.full(shape, 2, dtype), conductivity=np.ones(shape, dtype),
                heat_capacity=np.full(shape, 2, dtype), smoothing_length=dtype(1), dt=dtype(0.125),
                valid=np.ones(shape, bool), pair=np.tile(pair, (environments, 1, 1)),
                pair_valid=np.ones((environments, len(pair)), bool), fixed=np.zeros(shape, bool),
                boundary_heat_rate=np.zeros(shape, dtype), iterations=3)


def _dense(data, env):
    """Solve for nodal temperature changes, not for the slot heat variables."""
    pos, mass, rho, old, conductivity, capacity, power = (
        data[key][env].astype(np.float64) for key in
        ('pos', 'mass', 'density', 'temperature', 'conductivity', 'heat_capacity', 'boundary_heat_rate'))
    radius = float(data['smoothing_length'])
    step = np.broadcast_to(data['dt'], (len(data['pos']),))[env].item()
    valid, fixed = data['valid'][env], data['fixed'][env]
    free = valid & ~fixed
    source = step * power * valid
    pairs = data['pair'][env]
    incidence = np.zeros((len(pairs), len(old)))
    conductance = np.zeros(len(pairs))
    reservoirs = np.zeros(len(pairs), bool)
    for slot in np.flatnonzero(data['pair_valid'][env]):
        first, second = pairs[slot]
        if not (valid[first] and valid[second] and conductivity[first] and conductivity[second]):
            continue
        distance = np.linalg.norm(pos[first] - pos[second])
        mean = 2 / (1 / conductivity[first] + 1 / conductivity[second])
        volumes = mass[first] * mass[second] / (rho[first] * rho[second])
        conductance[slot] = 45 * mean * volumes * max(radius - distance, 0) / (np.pi * radius**6)
        incidence[slot, first], incidence[slot, second] = 1, -1
        reservoirs[slot] = fixed[first] and fixed[second]

    laplacian = step * incidence.T @ np.diag(conductance) @ incidence
    system = np.diag(capacity) + laplacian
    rhs = source - laplacian @ old
    damping = 1 / (1 + 2 * np.max(laplacian.diagonal()[free] / capacity[free], initial=0))
    change = np.where(free, source / capacity, 0)
    history = []
    for _ in range(data['iterations']):
        history.append(old + change)
        change[free] += damping * (rhs - system @ change)[free] / capacity[free]
    final = old + change
    heat = np.zeros(len(pairs))
    if history:
        weights = damping * (1 - damping) ** np.arange(len(history) - 1, -1, -1)
        heat = -step * conductance * (incidence @ (weights @ history))
        heat[reservoirs] = -step * conductance[reservoirs] * (incidence[reservoirs] @ old)
    expected = dict(pair_conductance=conductance, pair_heat=np.column_stack((heat, -heat)),
                    temperature=final, enthalpy=valid * capacity * final,
                    fixed_heat=fixed * (source + incidence.T @ heat),
                    residual=free * (rhs - system @ change))
    scales = dict(fixed_heat=abs(source) + abs(incidence.T) @ abs(heat),
                  residual=abs(source) + capacity * abs(old) + abs(system) @ abs(final))
    return expected, scales


def _compare(data):
    references = [_dense(data, env) for env in range(len(data['pos']))]
    result = sph_implicit_heat(**data)
    assert result.keys() == references[0][0].keys()
    for name, actual in result.items():
        assert actual.dtype == data['pos'].dtype
        expected = np.stack([values[name] for values, _ in references])
        if name in references[0][1]:
            scale = np.stack([scales[name] for _, scales in references])
            _check(actual, expected, scale, data['iterations'])
        else:
            _check(actual, expected)
    locked = data['fixed'] | ~data['valid']
    np.testing.assert_array_equal(result['temperature'][locked], data['temperature'][locked])
    assert not result['residual'][locked].any()
    assert not result['fixed_heat'][~data['fixed']].any()
    assert not result['pair_heat'][result['pair_conductance'] == 0].any()
    np.testing.assert_array_equal(result['pair_heat'][..., 0], -result['pair_heat'][..., 1])
    initial = data['temperature'].astype(float) * data['heat_capacity'] * data['valid']
    source = np.asarray(data['dt'], float).reshape(-1, 1) * data['boundary_heat_rate'] * data['valid']
    stored = result['enthalpy'].astype(float) + result['fixed_heat']
    received = initial + source
    env, slot = np.nonzero(data['pair_valid'])
    np.add.at(received, (env[:, None], data['pair'][env, slot]), result['pair_heat'][env, slot])
    scale = abs(initial) + np.stack([scales['fixed_heat'] for _, scales in references])
    _check(stored, received, scale, precision=data['pos'].dtype)
    _check(stored.sum(axis=1), (initial + source).sum(axis=1),
           (abs(initial) + abs(source)).sum(axis=1), precision=data['pos'].dtype)
    return result


@pytest.mark.parametrize('environments, rounds', [(1, 0), (7, 1), (7, 2), (129, 9)])
def test_dense_neighbors(dtype, environments, rounds):
    rng = np.random.default_rng(601)
    data = _case(dtype, 8, environments)
    for key, low, high in [('pos', 0, 1.25), ('temperature', 0, 4), ('density', 1, 3),
                           ('mass', 0.25, 1), ('heat_capacity', 1, 4), ('conductivity', 0.01, 3),
                           ('boundary_heat_rate', -1, 1)]:
        data[key][:] = rng.uniform(low, high, data[key].shape)
    data['valid'][:] = rng.random(data['valid'].shape) > 0.1
    data['fixed'][:] = rng.random(data['fixed'].shape) < 0.3
    neighbors = sph_cell_neighbors(data['pos'], data['valid'], np.zeros(3), 0.5, 1, 28)
    data.update(pair=neighbors.pair, pair_valid=neighbors.pair_valid, iterations=rounds,
                dt=rng.uniform(0.01, 0.25, environments).astype(dtype))
    _compare(data)


@pytest.mark.parametrize('conductivity', [0.0001, 1, 1000])
def test_equal_capacity_closed_form(dtype, conductivity):
    data = _case(dtype)
    data['conductivity'][:] = conductivity
    data['temperature'][0] = [0, 4]
    data['iterations'] = 1
    result = _compare(data)
    weight = float(data['conductivity'][0, 0]) * 45 / (16 * np.pi)
    heat = 4 * weight / (1 + weight)
    _check(result['pair_heat'], [[[heat, -heat]]])
    _check(result['temperature'], [[heat / 2, 4 - heat / 2]])
    _check(result['enthalpy'], [[heat, 8 - heat]])


def test_unequal_capacity_closed_form(dtype):
    data = _case(dtype)
    data['temperature'][0] = [4, 1]
    data['heat_capacity'][0] = [1, 4]
    data['boundary_heat_rate'][0] = [-2, 4]
    data['iterations'] = 32
    result = _compare(data)
    heat = (1.125 - 3.75) / (16 * np.pi / 45 + 1.25)
    _check(result['pair_heat'], [[[heat, -heat]]])
    _check(result['temperature'], [[3.75 + heat, 1.125 - heat / 4]])


@pytest.mark.parametrize('rounds', [0, 1, 4])
def test_unconverged_reservoir(dtype, rounds):
    data = _case(dtype)
    data['iterations'] = rounds
    data['temperature'][0] = [1, 3]
    data['conductivity'][:] = 20
    data['fixed'][0, 1] = True
    data['boundary_heat_rate'][0] = [2, -1]
    result = _compare(data)
    settled = result['pair_heat'][0, 0, 0]
    assert result['residual'][0, 0] > 1
    _check(result['fixed_heat'], [[0, -0.125 - float(settled)]])
    _check(result['enthalpy'], [[2.25 + float(settled), 6]])


def test_repeated_reversed_and_fixed_edges(dtype):
    data = _case(dtype, 4)
    data['temperature'][0] = [1, 3, 4, 0]
    data['fixed'][0, :2] = True
    data['pair'][0] = [[0, 1], [1, 2], [2, 1], [1, 2], [2, 3], [3, 0]]
    result = _compare(data)
    heat = result['pair_heat'][0, :, 0]
    assert heat[0] > 0 and heat[1] == -heat[2] == heat[3] > 0 and heat[-1] == 0


@pytest.mark.parametrize('mode', ['empty', 'insulated', 'padding', 'zero_dt', 'invalid', 'cutoff'])
def test_no_exchange(dtype, mode):
    data = _case(dtype)
    data['fixed'][0, 1] = True
    data['boundary_heat_rate'][0] = [-4, 1]
    if mode == 'empty':
        data.update(pair=data['pair'][:, :0], pair_valid=data['pair_valid'][:, :0])
    elif mode == 'insulated':
        data['conductivity'][0, 0] = 0
    elif mode == 'padding':
        data['pair_valid'][:] = False
        data['pair'][:] = [-1, 100]
    elif mode == 'zero_dt':
        data['dt'] = dtype(0)
    elif mode == 'invalid':
        data['valid'][0, 1] = False
    else:
        data['pos'][0, 1, 0] = 1
    result = _compare(data)
    assert not result['pair_heat'].any() and not result['residual'].any()
    np.testing.assert_array_equal(result['temperature'], [[2 if mode == 'zero_dt' else 1.75, 2]])


def test_coincident_and_bad_material(dtype):
    data = _case(dtype, 4)
    data['pos'][:] = 0
    data['temperature'][0] = [1, 2, 3, 4]
    data['density'][0, 2] = 0
    data['heat_capacity'][0, 3] = np.nan
    data['boundary_heat_rate'][0, 2:] = 1
    result = sph_implicit_heat(**data)
    _check(result['pair_conductance'], [[45 / np.pi, 0, 0, 0, 0, 0]])
    assert not result['pair_heat'][0, 1:].any()
    np.testing.assert_array_equal(result['temperature'][0, 2:], [3, 4])
    assert not result['enthalpy'][0, 2:].any()


def test_isolated_signed_zero(dtype):
    data = _case(dtype, 1)
    data['temperature'][:] = -0.0
    result = _compare(data)
    assert np.signbit(result['temperature']).all()


@pytest.mark.parametrize('key, value', [('iterations', -1), ('iterations', 1.5), ('dt', -1),
                                        ('smoothing_length', 0), ('pair', [[[0, 0]]]), ('pair', [[[0, 2]]])])
def test_invalid_input(key, value):
    data = _case(np.float64)
    data[key] = value
    with pytest.raises(ValueError):
        sph_implicit_heat(**data)


def _kernel_case(kind, nenv, iterations):
    shape = (nenv, 4)

    def rows(values):
        return np.broadcast_to(np.array(values, np.float32), shape).copy()

    pos = np.zeros((*shape, 3), np.float32)
    pos[:, 1:] = [[.25, 0, 0], [.5, .25, 0], [.5, .5, .25]]
    pair = np.tile([[0, 1], [1, 2], [2, 3], [3, 0], [0, 1]], (nenv, 1, 1))
    data = dict(pos=pos, mass=rows([1, .75, 1.5, 2]), density=rows([1, 2, 1, 2]),
                conductivity=rows([1, 3, .5, 2]), temperature=rows([1, -2, 5, 3]),
                heat_capacity=rows([2, 1, 4, 3]), smoothing_length=1., dt=.125,
                valid=np.ones(shape, bool), fixed=np.zeros(shape, bool), boundary_heat_rate=rows([1, 0, -2, 3]),
                pair=pair, pair_valid=np.ones(pair.shape[:2], bool), iterations=iterations)
    if kind == 'dynamic':
        rng = np.random.default_rng(160)
        for env in range(nenv):
            pair[env] = rng.permutation(4)[pair[env]]
        data['pair_valid'] = rng.random(pair.shape[:2]) > .25
        pair[~data['pair_valid']] = [-11, 999]
        data['fixed'] = rng.random(shape) < .3
        data['dt'] = np.linspace(0, .2, nenv, dtype=np.float32)
        data['temperature'] += rng.uniform(-1, 1, shape).astype(np.float32)
        data['conductivity'] *= rng.uniform(.5, 2, shape).astype(np.float32)
    elif kind == 'isothermal':
        data['temperature'].fill(-0.)
        data['boundary_heat_rate'].fill(0)
    elif kind == 'isolated':
        data['pair'], data['pair_valid'] = pair[:, :0], data['pair_valid'][:, :0]
    elif kind == 'reservoirs':
        data['fixed'][:, :2] = True
        data['fixed'][0] = True
        data['dt'] = .75
    elif kind == 'support':
        pos[:, 1:] = [[0, 0, 0], [1, 0, 0], [0, 0, 1.25]]
    elif kind == 'radius':
        data['smoothing_length'] = 1.25
        data['pair'][:, -1] = [1, 0]
        data['fixed'][:, 2] = True
        data['boundary_heat_rate'][:, 3] = -4
    elif kind == 'invalid':
        data['conductivity'][0, 0] = 0
        data['density'][1, 1] = np.inf
        data['mass'][2, 2] = -1
        data['valid'][3, 3] = False
        data['heat_capacity'][4, 0] = 0
        data['temperature'][5, 1] = np.nan
        pos[6, 2, 2] = np.nan
    return data


def _compiled(data, folder, monkeypatch):
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.sph.transport.sph_implicit_heat import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled.fresh()
    inputs = data.copy()
    iterations = inputs.pop('iterations')
    packed, count, slots = device._pack(**inputs)
    kernel = device.build(count, max(1, slots), iterations)
    assert kernel.instructions['DMA'] == 19 and 0 < kernel.sbuf_peak <= CAPACITY
    batches = []
    for index, args in enumerate(kernel.batches(packed)):
        artifacts = folder / str(index)
        artifacts.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    tails = ((slots,), (slots, 2), (count,), (count,), (count,), (count,))
    return {name: np.concatenate(parts)[:packed.nenv, 0, :tail[0]].reshape(packed.nenv, *tail)
            for name, parts, tail in zip(kernel.writes, zip(*batches, strict=True), tails, strict=True)}


def _kernel_compare(data, actual, expected):
    assert actual.keys() == expected.keys()
    step = np.broadcast_to(np.float32(data['dt']), (len(data['pos']),))
    active = data['valid'] & np.isfinite(data['pos']).all(axis=2)
    for name in ('temperature', 'boundary_heat_rate', 'conductivity', 'mass', 'density', 'heat_capacity'):
        active &= np.isfinite(data[name])
    for name in ('mass', 'density', 'heat_capacity'):
        active &= data[name] > 0
    active &= data['conductivity'] >= 0
    source = abs(step[:, None] * np.where(active, data['boundary_heat_rate'], 0)).astype(float)
    settled, demand = source.copy(), source.copy()
    env, slot = np.nonzero(expected['pair_conductance'])
    left, right = data['pair'][env, slot].T
    final = expected['temperature']
    target = step[env] * expected['pair_conductance'][env, slot] * (final[env, right] - final[env, left])
    for end in (left, right):
        np.add.at(settled, (env, end), abs(expected['pair_heat'][env, slot, 0]))
        np.add.at(demand, (env, end), abs(target))
    demand[active] += abs(data['heat_capacity'][active] * (final[active] - data['temperature'][active]))
    scales = {'fixed_heat': settled, 'residual': demand}
    for name, ref in expected.items():
        got = actual[name]
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        exact = ~np.isfinite(ref)
        if name == 'temperature':
            exact |= data['fixed'] | (ref == data['temperature'])
        else:
            exact |= ref == 0 if name != 'residual' else data['fixed'] | ~active
        np.testing.assert_array_equal(got[exact].view(np.uint32), ref[exact].view(np.uint32), err_msg=name)
        scale = scales.get(name, abs(ref.astype(float)))
        rounds = max(1, data['iterations']) if name in scales else 1
        bound = 16 * np.finfo(np.float32).eps * rounds * (scale + 1)
        ratio = abs(got.astype(float) - ref) / bound
        worst = np.max(ratio[~exact], initial=0.)
        assert worst <= 1, (name, worst)
    np.testing.assert_array_equal(actual['pair_heat'][..., 0], -actual['pair_heat'][..., 1])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('kind', 'nenv', 'iterations'), [
    ('zero', 1, 0), ('first', 1, 1), ('repeated', 7, 4), ('dynamic', 129, 3), ('isothermal', 7, 2),
    ('isolated', 1, 2), ('reservoirs', 7, 2), ('support', 1, 2), ('invalid', 7, 2), ('radius', 1, 3),
])
def test_heat(kind, nenv, iterations, level, tmp_path, monkeypatch):
    import nki

    from neuron_sim.sph.transport.sph_implicit_heat import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    data = _kernel_case(kind, nenv, iterations)
    expected = reference(**data)
    if level == 'nki':
        with simulator_only(), patch.object(nki, 'simulate', wraps=nki.simulate) as launches:
            actual = device.sph_implicit_heat(**data)
        assert launches.call_count == (nenv + 127) // 128
    else:
        actual = _compiled(data, tmp_path, monkeypatch)
    _kernel_compare(data, actual, expected)
