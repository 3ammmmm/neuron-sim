"""Both simulators must commit opposite heat ledgers from the same live state.

Closed-form exchanges, dense reference and independent energy balances.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.deformable.sph_cable_heat.reference import sph_cable_heat
from tests.support import compiled

CASES = ('forward', 'reverse', 'limited', 'shared', 'empty', 'capacity', 'masked', 'degenerate',
         'zero_step', 'zero_conductance', 'moving', 'tail')


def _case(name):
    if name in ('forward', 'reverse', 'limited'):
        return dict(pos=np.zeros((1, 1, 3), np.float32), temperature=-8 if name == 'reverse' else 16,
                    heat_capacity=2, position=[[[0, 0, 0], [2, 0, 0]]], node_temperature=[4, 12],
                    node_heat_capacity=[6, 2], edges=[[0, 1]], fraction=0, smoothing_length=1,
                    conductance=1, dt=8 if name == 'limited' else .25)
    count = 129 if name == 'tail' else 7
    rng = np.random.default_rng(127)
    pos = rng.uniform(-.5, .5, (count, 4, 3)).astype(np.float32)
    position = np.tile(np.array([[-1, 0, 0], [0, .25, 0], [1, 0, .5]], np.float32), (count, 1, 1))
    data = dict(pos=pos, position=position, temperature=rng.uniform(5, 9, (count, 4)).astype(np.float32),
                node_temperature=[1, 2, 3], heat_capacity=[1, 2, 3, 4], node_heat_capacity=[2, 1, 3],
                mass=[1, 3, 2, 1], density=[2, 1, 4, 1], edges=[[0, 1], [0, 1], [1, 2]],
                fraction=[.25, .75, .5], arc_weight=[.375, .625, 1], smoothing_length=2,
                conductance=[2, 3, 1], dt=np.linspace(.1, 8, count, dtype=np.float32))
    if name == 'shared':
        data.update(temperature=[8, -2, 6, 0], dt=12)
    elif name == 'empty':
        pos[:, :, 2] += 5
    elif name == 'capacity':
        data.update(heat_capacity=[0, -1, 1, 2], node_heat_capacity=[1, 2, 0])
    elif name == 'masked':
        pos[1, 2, 0] = np.nan
        data['temperature'][2, 2] = np.inf
        data.update(valid=[True, False, True, True], node_valid=[True, True, False],
                    edge_valid=[True, False, True], density=[2, 1, 4, 0])
    elif name == 'degenerate':
        position[:, 0] = position[:, 1]
        data.update(arc_weight=[1, 1, 0])
    elif name == 'zero_step':
        data.update(dt=0)
    elif name == 'zero_conductance':
        data.update(conductance=0)
    elif name == 'moving':
        position[::2, :, 1] += 4
        pos[1::2, 0, 0] += 5
        data.update(fraction=rng.uniform(.1, .9, (count, 3)).astype(np.float32))
    elif name == 'tail':
        position[:, :, 0] *= rng.uniform(.75, 1.25, (count, 1))
        data['temperature'][-1] *= -1
    return data


def _check(data, actual):
    expected = sph_cable_heat(**data)
    assert actual._fields == expected._fields
    np.testing.assert_array_equal(actual.sample_valid, expected.sample_valid, strict=True)
    bound = 16 * np.finfo(np.float32).eps
    left, right = np.asarray(data['edges']).T
    position = np.asarray(data['position'], np.float32)
    origin = position[:, left]
    center = origin + np.asarray(data['fraction'], np.float32)[..., None] * (position[:, right] - origin)
    distance = np.linalg.norm(center[:, :, None] - data['pos'][:, None], axis=-1)
    radius = data['smoothing_length']
    near = np.any(abs(distance - radius) <= bound * (radius + 1), axis=-1)
    assert near.sum() <= .01 * near.size
    ledger = np.concatenate((actual.particle_heat, actual.node_heat), axis=1).astype(float)
    scale = np.concatenate((expected.particle_heat, expected.node_heat), axis=1).astype(float)
    assert np.all(abs(ledger.sum(axis=1)) <= bound * (1 + abs(scale).sum(axis=1)))
    for name in expected._fields[:-1]:
        result, reference = getattr(actual, name), getattr(expected, name)
        assert result.shape == reference.shape and result.dtype == reference.dtype == np.float32
        fixed = ~np.isfinite(reference) | (reference == 0)
        if name.endswith('temperature'):
            fixed |= (expected.particle_heat if name == 'temperature' else expected.node_heat) == 0
        np.testing.assert_array_equal(result[fixed].view(np.uint32), reference[fixed].view(np.uint32), err_msg=name)
        target = reference[~fixed].astype(float)
        error = abs(result[~fixed] - target)
        ratio = error / (bound * (1 + abs(target)))
        assert ratio.max(initial=0) <= 1, name


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
def test_nki(name):
    from neuron_sim.coupling.deformable.sph_cable_heat import kernel as device

    data = _case(name)
    _check(data, device.run(**data))


@pytest.mark.compiled
@pytest.mark.parametrize('name', CASES)
def test_trn2(name, tmp_path):
    from neuron_sim.coupling.deformable.sph_cable_heat import kernel as device

    compiler = compiled.namespace()['compile_trn2']
    data = _case(name)
    state = device.prepare(**data)
    program = device.build(nparticle=state.pos.shape[1], nnode=state.position.shape[1], edges=data['edges'])
    chunks = []
    for batch, inputs in enumerate(program.batches(state)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        neff, outputs = compiler(program.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for field, output in zip(program.writes, outputs, strict=True):
            assert output.shape == (128, 1, getattr(state, field).shape[1], 1)
            assert output.dtype == (np.int32 if field == 'sample_valid' else np.float32)
        assert np.isin(outputs[-1], [0, 1]).all()
        chunks.append(outputs)
    fields = [np.concatenate(parts)[:state.nenv, 0, :, 0] for parts in zip(*chunks, strict=True)]
    fields[-1] = fields[-1].astype(bool)
    _check(data, device.CableHeat(*fields))


@pytest.fixture(params=[np.float32, np.float64])
def case(request):
    dtype = request.param
    return dict(pos=np.array([[[0, 0, 0]]], dtype), temperature=np.array([[16]], dtype), heat_capacity=2,
                position=np.array([[[0, 0, 0], [2, 0, 0]]], dtype), node_temperature=np.array([[4, 12]], dtype),
                node_heat_capacity=[6, 2], edges=[[0, 1]], fraction=0, smoothing_length=1, conductance=1, dt=.25)


@pytest.mark.parametrize('step, heat', [(.25, 6), (8, 18), (0, 0)])
@pytest.mark.parametrize('direction', [1, -1])
def test_two_capacities(case, step, heat, direction):
    case['temperature'][:] = 4 + direction * 12
    result = sph_cable_heat(**dict(case, dt=step))
    amount = direction * heat
    np.testing.assert_array_equal(result.sample_valid, [[True]])
    np.testing.assert_array_equal(result.sample_heat, [[amount]])
    np.testing.assert_array_equal(result.node_heat, [[amount, 0]])
    np.testing.assert_array_equal(result.particle_heat, [[-amount]])
    np.testing.assert_array_equal(result.temperature, [[4 + direction * 12 - amount / 2]])
    np.testing.assert_array_equal(result.node_temperature, [[4 + amount / 6, 12]])


def test_quadrature(case):
    case.update(edges=[[0, 1], [0, 1]], fraction=[.25, .75], arc_weight=[.25, .75], smoothing_length=2)
    result = sph_cable_heat(**case)
    np.testing.assert_array_equal(result.sample_heat, [[1.25, 2.25]])
    np.testing.assert_array_equal(result.node_heat, [[1.5, 2]])
    np.testing.assert_array_equal(result.node_temperature, [[4.25, 13]])
    np.testing.assert_array_equal(result.temperature, [[14.25]])


def test_shared_capacity(case):
    dtype = case['pos'].dtype
    case.update(pos=np.zeros((1, 2, 3), dtype), mass=[1, 6], density=[1, 2], heat_capacity=[1, 3],
                edges=[[0, 1], [0, 1]], node_heat_capacity=4, dt=8)
    result = sph_cable_heat(**case)
    np.testing.assert_array_equal(result.temperature, [[10, 10]])
    np.testing.assert_array_equal(result.node_temperature, [[10, 12]])
    np.testing.assert_array_equal(result.particle_heat, [[-6, -18]])
    np.testing.assert_array_equal(result.sample_heat, [[12, 12]])
    np.testing.assert_array_equal(result.node_heat, [[24, 0]])


@pytest.mark.parametrize('change', [dict(valid=False), dict(node_valid=[True, False]), dict(edge_valid=False),
                                    dict(heat_capacity=0), dict(node_heat_capacity=np.nan), dict(density=0),
                                    dict(arc_weight=0), dict(edges=[[0, 0]]), dict(fraction=1)])
def test_no_support(case, change):
    with np.errstate(all='raise'):
        result = sph_cable_heat(**dict(case, **change))
    np.testing.assert_array_equal(result.sample_valid, [[False]])
    for heat in result[2:5]:
        np.testing.assert_array_equal(heat, 0)
    for actual, name in zip(result[:2], ('temperature', 'node_temperature'), strict=True):
        assert actual.tobytes() == case[name].tobytes()


def test_dynamic_support(case):
    case['pos'] = np.array([[[0, 0, 0], [4, 0, 0], [np.nan, 0, 0]]], case['pos'].dtype)
    with np.errstate(all='raise'):
        for shift, expected in [(0, [-6, 0, 0]), (4, [0, -6, 0]), (6, [0, 0, 0])]:
            case['position'][0, :, 0] = [shift, shift + 2]
            result = sph_cable_heat(**case)
            np.testing.assert_array_equal(result.particle_heat, [expected])
            np.testing.assert_array_equal(result.sample_valid, [[shift != 6]])


def test_zero_conductance(case):
    result = sph_cable_heat(**dict(case, conductance=0))
    np.testing.assert_array_equal(result.sample_valid, [[True]])
    np.testing.assert_array_equal(result.temperature, case['temperature'])
    np.testing.assert_array_equal(result.node_temperature, case['node_temperature'])
    for heat in result[2:5]:
        np.testing.assert_array_equal(heat, 0)


def test_empty_table(case):
    result = sph_cable_heat(**dict(case, edges=np.empty((0, 2), int)))
    assert result.sample_valid.shape == result.sample_heat.shape == (1, 0)
    np.testing.assert_array_equal(result.temperature, case['temperature'])
    np.testing.assert_array_equal(result.node_temperature, case['node_temperature'])
    np.testing.assert_array_equal(result.particle_heat, 0)
    np.testing.assert_array_equal(result.node_heat, 0)


def test_energy_balance(case):
    case.update(pos=np.array([[[0, 0, 0], [.5, 0, 0]]], case['pos'].dtype), temperature=[16, 8],
                node_heat_capacity=[2, 4], fraction=.25, edges=[[0, 1], [0, 1]], arc_weight=[.25, .75])
    result = sph_cable_heat(**case)
    ledger = np.concatenate((result.particle_heat, result.node_heat), axis=1).astype(float)
    assert np.any(ledger != 0)
    bound = 16 * np.finfo(case['pos'].dtype).eps
    reference_heat = .5 * (10 * 27 + 2 * 64) / 91
    ledger_ratio = abs(ledger.sum()) / (bound * (1 + 2 * reference_heat))
    assert ledger_ratio <= 1
    fluid = 2 * (result.temperature.astype(float) - case['temperature'])
    cable = (result.node_temperature.astype(float) - case['node_temperature']) * case['node_heat_capacity']
    energy_ratio = abs(fluid.sum() + cable.sum()) / (bound * (1 + 2 * (2 * 24 + 2 * 4 + 4 * 12)))
    assert energy_ratio <= 1


def dense_reference(data, env):
    edges = data['edges']
    points, nodes, temp, node_temp, capacity, node_capacity, fraction, mass, density = (
        data[key][env].astype(float) for key in ('pos', 'position', 'temperature', 'node_temperature',
                                                'heat_capacity', 'node_heat_capacity', 'fraction', 'mass', 'density'))
    basis = np.zeros((len(edges), len(nodes)))
    request = np.zeros((len(edges), len(points)))
    for row, (start, end) in enumerate(edges):
        basis[row, start] = 1 - fraction[row]
        basis[row, end] = fraction[row]
        if not data['edge_valid'][env, row]:
            continue
        center = basis[row] @ nodes
        for particle, point in enumerate(points):
            if data['valid'][env, particle]:
                distance = np.linalg.norm(point - center)
                request[row, particle] = mass[particle] / density[particle] * max(0., 1 - (distance / 2)**2)**3
        if request[row].sum():
            length = np.linalg.norm(nodes[end] - nodes[start])
            budget = float(data['dt'][env]) * length * data['arc_weight'][row] * data['conductance'][row]
            request[row] *= budget / request[row].sum()
    particle_use = request.sum(axis=0) / capacity
    cable_use = basis @ ((basis.T @ request.sum(axis=1)) / node_capacity)
    exchange = request / np.maximum(1, np.add.outer(cable_use, particle_use))
    exchange *= temp - (basis @ node_temp)[:, None]
    particle = -exchange.sum(axis=0)
    sample = exchange.sum(axis=1)
    node = basis.T @ sample
    expected = (temp + particle / capacity, node_temp + node / node_capacity, particle, node, sample)
    scales = (abs(expected[0]), abs(expected[1]), abs(exchange).sum(axis=0), basis.T @ abs(sample),
              abs(exchange).sum(axis=1))
    distance = np.linalg.norm((basis @ nodes)[:, None] - points, axis=-1)
    threshold = np.any(abs(distance - 2) <= 16 * np.finfo(np.float32).eps * 3, axis=1)
    return expected, scales, request.any(axis=1), threshold.sum()


@pytest.mark.parametrize('count', [7, 129])
def test_batch(case, count):
    dtype = case['pos'].dtype
    rng = np.random.default_rng(27)

    def draw(low, high, *shape):
        return rng.uniform(low, high, (count, *shape)).astype(dtype)

    case.update(pos=draw(-1, 1, 5, 3), position=draw(-.75, .75, 4, 3), edges=np.array([[0, 1], [1, 2], [3, 1]]),
                temperature=draw(1, 6, 5), node_temperature=draw(1, 6, 4), heat_capacity=draw(1, 3, 5),
                node_heat_capacity=draw(1, 3, 4), mass=draw(1, 2, 5), density=draw(1, 2, 5), smoothing_length=2,
                fraction=draw(.1, .9, 3), arc_weight=[1, .5, .75], conductance=[2, 1, 4], dt=draw(.05, 3),
                valid=draw(0, 1, 5) > .2, edge_valid=draw(0, 1, 3) > .15)
    case['pos'][0] += 6
    for value in case.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    result = sph_cable_heat(**case)
    assert result.sample_valid.dtype == np.bool_
    assert all(field.dtype == dtype for field in result[:-1])
    bound = 16 * np.finfo(dtype).eps
    maxima = np.zeros(7)
    threshold_count = 0
    for env in range(count):
        expected, scales, supported, near = dense_reference(case, env)
        threshold_count += near
        np.testing.assert_array_equal(result.sample_valid[env], supported)
        for index, prefix in enumerate(('', 'node_')):
            unchanged = expected[index + 2] == 0
            assert result[index][env, unchanged].tobytes() == case[prefix + 'temperature'][env, unchanged].tobytes()
        for index, (actual, target, scale) in enumerate(zip(result[:-1], expected, scales, strict=True)):
            error = abs(actual[env].astype(float) - target) / (bound * (1 + scale))
            maxima[index] = np.maximum(maxima[index], error.max())
        ledger = np.concatenate((result.particle_heat[env], result.node_heat[env])).astype(float)
        energy = []
        magnitude = 0.
        for index, prefix in enumerate(('', 'node_')):
            before = case[prefix + 'temperature'][env].astype(float)
            capacity = case[prefix + 'heat_capacity'][env].astype(float)
            energy.extend((result[index][env].astype(float) - before) * capacity)
            magnitude += np.sum(capacity * (abs(before) + abs(expected[index])))
        maxima[5] = max(maxima[5], abs(ledger.sum()) / (bound * (1 + sum(abs(expected[2])) + sum(abs(expected[3])))))
        maxima[6] = max(maxima[6], abs(sum(energy)) / (bound * (1 + magnitude)))
    assert threshold_count <= result.sample_valid.size * .01
    assert np.all(maxima <= 1)


@pytest.mark.parametrize('change', [dict(dt=-1), dict(edges=[[0, 2]]), dict(fraction=1.1), dict(arc_weight=-1),
                                    dict(conductance=np.inf), dict(smoothing_length=0), dict(valid=1)])
def test_bad_input(case, change):
    with pytest.raises(ValueError):
        sph_cable_heat(**dict(case, **change))
