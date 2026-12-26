"""Scalar valve ledger and independent tetrahedral volume derivatives, then the kernel against the ledger.

The kernel cases compare both NKI execution levels with the float32 valve ledger.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_chamber_valves.reference import ChamberValveStep, pbd_chamber_valves
from tests.support import compiled
from tests.support.chip_probe import resources

CELLS = np.array([[0, 1, 2, 3], [0, 2, 1, 4], [1, 2, 3, 5]])
FACES = np.array([[0, 2, 1], [1, 2, 3], [0, 1, 3], [0, 3, 2]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1, chambers=2, edges=((0, 1),)):
    points = [[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1], [0, 0, -2], [2, 3, 1]]
    position = np.tile(np.array(points, dtype), (count, 1, 1))
    return dict(timestep=dtype(.125), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.zeros(position.shape[:2], dtype),
                valid=np.ones(position.shape[:2], bool), triangles=CELLS[:chambers, FACES].reshape(-1, 3),
                face_chamber=np.repeat(np.arange(chambers), 4), valves=np.array(edges, int).reshape(-1, 2),
                inventory=np.tile(np.array([4, 2, 1][:chambers], dtype), (count, 1)),
                external_pressure=np.ones((count, chambers), dtype), one_way=np.zeros(len(edges), bool),
                opening=np.ones((count, len(edges)), dtype), conductance=np.ones((count, len(edges)), dtype))


def _check(actual, expected, scale=None):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    error = abs(actual.astype(float) - expected)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    assert np.all(error <= bound), np.max(error / bound)


def _volume(points, cells):
    corners = points[..., cells, :]
    return np.linalg.det(corners[..., 1:, :] - corners[..., :1, :]) / 6


def _reference(data, env):
    points = data['position'][env].astype(float)
    gas = data['inventory'][env].astype(float)
    cells = CELLS[:len(gas)]
    dt = float(data['timestep'])
    initial = _volume(points, cells)
    pressure = gas / initial
    ledger = [[] for _ in gas]
    flow = np.zeros(len(data['valves']))
    flow_scale = np.zeros_like(flow)
    for edge, (left, right) in enumerate(data['valves']):
        change = pressure[left] - pressure[right]
        if change < 0 and data['one_way'][edge]:
            continue
        src, dst = (left, right) if change >= 0 else (right, left)
        rate = change * float(data['opening'][env, edge]) * float(data['conductance'][env, edge])
        ledger[src].append((edge, dst, rate))
    updated = gas.copy()
    for src, requests in enumerate(ledger):
        total = sum(abs(rate) for _, _, rate in requests)
        for edge, dst, rate in requests:
            flow[edge] = rate if total * dt <= gas[src] else gas[src] / dt * (rate / total)
            if flow[edge] != 0:
                gain = abs(flow[edge]) / (pressure[src] - pressure[dst])
                flow_scale[edge] = gain * (pressure[src] + pressure[dst])
            updated[src] -= abs(flow[edge]) * dt
            updated[dst] += abs(flow[edge]) * dt
    load = updated / initial
    probes = np.eye(points.size).reshape(-1, *points.shape)
    derivative = (_volume(points + probes, cells) - _volume(points - probes, cells)) / 2
    terms = derivative * (load - data['external_pressure'][env])
    force = terms.sum(axis=1).reshape(points.shape)
    weights = data['inv_mass'][env, :, None].astype(float)
    speed = data['velocity'][env].astype(float) + dt * (data['acceleration'][env] + weights * force)
    speed[weights[:, 0] == 0] = 0
    end = points + dt * speed
    volume = _volume(end, cells)
    scales = dict(flow=flow_scale, node_force=abs(terms).sum(axis=1).reshape(points.shape),
                  velocity=(abs(end) + abs(points)) / dt)
    return dict(inventory=updated, pressure=updated / volume, volume=volume, flow=flow, node_force=force,
                load_pressure=load, position=end, velocity=speed), scales


def _verify(data):
    snapshot = {key: value.copy() for key, value in data.items()}
    result = pbd_chamber_valves(**data)
    for key, value in snapshot.items():
        np.testing.assert_array_equal(data[key], value)
    assert all(field.dtype == data['position'].dtype for field in result)
    assert np.all(result.inventory >= 0)
    _check(result.inventory.sum(axis=1), data['inventory'].astype(float).sum(axis=1))
    fixed = data['inv_mass'] == 0
    np.testing.assert_array_equal(result.position[fixed], data['position'][fixed])
    np.testing.assert_array_equal(result.velocity[fixed], 0)
    for env in range(len(result.position)):
        expected, scales = _reference(data, env)
        for name, reference in expected.items():
            _check(getattr(result, name)[env], reference, scales.get(name))
    return result


def test_equilibrium(dtype):
    data = _case(dtype)
    data['inventory'][:] = [2, 4]
    data['external_pressure'][:] = 2
    data['inv_mass'][:] = 1
    result = _verify(data)
    np.testing.assert_array_equal(result.flow, 0)
    np.testing.assert_array_equal(result.node_force, 0)
    np.testing.assert_array_equal(result.position, data['position'])
    np.testing.assert_array_equal(result.inventory, data['inventory'])


def test_equalize_in_one_step(dtype):
    data = _case(dtype)
    data['timestep'] = dtype(.5)
    data['position'][0, 4, 2] = -1
    result = _verify(data)
    np.testing.assert_array_equal(result.pressure, [[3, 3]])
    data['inventory'] = result.inventory
    np.testing.assert_array_equal(_verify(data).flow, 0)


def test_bipyramid(dtype):
    data = _case(dtype, chambers=1, edges=())
    data['triangles'] = CELLS[:2, FACES[1:]].reshape(-1, 3)[[3, 1, 4, 2, 5, 0]]
    data['face_chamber'] = np.zeros(6, int)
    data['position'] += np.array([8, -4, 2], dtype)
    data['inventory'][:] = 6
    result = pbd_chamber_valves(**data)
    np.testing.assert_array_equal(result.volume, [[3]])
    np.testing.assert_array_equal(result.pressure, [[2]])
    np.testing.assert_array_equal(result.node_force[0, 3:], [[0, 0, 1], [0, 0, -1], [0, 0, 0]])
    np.testing.assert_array_equal(result.node_force.sum(axis=1), 0)


def test_relaxation(dtype):
    data = _case(dtype)
    for step in range(8):
        result = _verify(data)
        _check(result.flow, np.array([[3 * (.8125 ** step)]]))
        data['inventory'] = result.inventory


@pytest.mark.parametrize('one_way', [False, True])
def test_direction(dtype, one_way):
    data = _case(dtype, 2)
    data['inventory'][1] = [1, 8]
    data['one_way'][:] = one_way
    data['opening'][:] = .5
    result = _verify(data)
    np.testing.assert_array_equal(result.flow[:, 0], [1.5, 0 if one_way else -1.5])
    if one_way:
        np.testing.assert_array_equal(result.inventory[1], data['inventory'][1])


def test_shared_budget(dtype):
    data = _case(dtype, chambers=3, edges=((0, 1), (2, 0), (0, 1), (1, 2)))
    data['conductance'][:] = [16, 24, 4, 80]
    result = _verify(data)
    np.testing.assert_array_equal(result.inventory[:, 0], 0)
    np.testing.assert_array_equal(result.flow[:, 3], 16)
    _check(abs(result.flow[:, :3]).sum(axis=1), np.array([32]))


@pytest.mark.parametrize('mode', ['closed', 'zero_conductance', 'empty'])
def test_sealed_motion(dtype, mode):
    data = _case(dtype, edges=() if mode == 'empty' else ((0, 1),))
    data['opening' if mode == 'closed' else 'conductance'][:] = 0
    data['inv_mass'][0, 3] = 2
    data['velocity'][0, 3, 2] = .25
    result = _verify(data)
    np.testing.assert_array_equal(result.inventory, data['inventory'])
    np.testing.assert_array_equal(result.flow, 0)
    assert result.pressure[0, 0] < result.load_pressure[0, 0]
    assert result.velocity[0, 3, 2] == 1


def test_motion_reverses_drop(dtype):
    data = _case(dtype)
    data['inventory'][:] = [1.25, 2]
    data['inv_mass'][0, 3] = 1
    data['velocity'][0, 3, 2] = 4
    first = _verify(data)
    data.update(position=first.position, velocity=first.velocity, inventory=first.inventory)
    second = _verify(data)
    assert first.flow.item() > 0 > second.flow.item()


def test_network(dtype):
    data = _case(dtype, 129, 3, ((0, 1), (1, 2), (2, 0), (1, 0)))
    rng = np.random.default_rng(84)
    data['one_way'][:] = [False, True, False, True]
    for name, low, high in [('inventory', 0, 5), ('conductance', 0, 12), ('opening', 0, 1),
                            ('velocity', -.2, .2), ('acceleration', -.4, .4), ('inv_mass', .1, 1),
                            ('external_pressure', .5, 2)]:
        data[name][:] = rng.uniform(low, high, data[name].shape)
    data['position'] += rng.uniform(-.05, .05, data['position'].shape).astype(dtype)
    data['opening'][::5] = 0
    data['inv_mass'][::2, 1] = 0
    data['inventory'][1, 2] = 0
    result = _verify(data)
    np.testing.assert_array_equal(result.inventory[::5], data['inventory'][::5])
    np.testing.assert_array_equal(result.flow[::5], 0)
    assert np.all(result.flow[:, data['one_way']] >= 0)


@pytest.mark.parametrize('name,value', [('inventory', -1), ('conductance', np.inf), ('opening', 1.01),
                                        ('external_pressure', np.nan)])
def test_parameters(dtype, name, value):
    data = _case(dtype)
    data[name][0, 0] = value
    with pytest.raises(ValueError):
        pbd_chamber_valves(**data)


@pytest.mark.parametrize('fault', ['open', 'repeated', 'flipped', 'inverted', 'collapsed', 'padding',
                                   'shared_winding', 'bad_label', 'self_loop', 'bad_endpoint'])
def test_topology(dtype, fault):
    data = _case(dtype)
    faces = data['triangles']
    if fault == 'open':
        data.update(triangles=faces[:-1], face_chamber=data['face_chamber'][:-1])
    elif fault == 'repeated':
        faces[1] = faces[0]
    elif fault == 'flipped':
        faces[1] = faces[1, ::-1]
    elif fault == 'inverted':
        data['position'][0, 3, 2] = -1
    elif fault == 'collapsed':
        data['position'][0, 3] = 0
    elif fault == 'padding':
        data['valid'][0, 2] = False
    elif fault == 'shared_winding':
        faces[4:] = faces[4:, ::-1]
    elif fault == 'bad_label':
        data['face_chamber'][0] = -1
    elif fault == 'self_loop':
        data['valves'][0] = 1
    else:
        data['valves'][0, 1] = 2
    with pytest.raises(ValueError):
        pbd_chamber_valves(**data)


CASES = [('shared', 1), ('reverse', 7), ('check', 7), ('switch', 7), ('vacuum', 3), ('deform', 9),
         ('sealed', 1), ('tail', 129), ('empty', 7)]


def _frame(case, count):
    edges = ((0, 1), (2, 0), (0, 1), (1, 2))
    if case in ('sealed', 'reverse', 'check', 'switch'):
        edges = ((0, 1), (1, 0))
    if case == 'empty':
        edges = ()
    data = _case(np.float32, count, 3 if len(edges) == 4 else 2, edges)
    if case == 'shared':
        data['conductance'][:] = [16, 24, 4, 80]
    elif case in ('reverse', 'check', 'switch'):
        data['inventory'][1::2] = [1, 8]
        data['opening'][:, 1] = .375
        data['one_way'][:] = case == 'check'
    elif case == 'vacuum':
        data['inventory'][:] = [[0, 0, 0], [0, 4, 0], [4, 0, 0]]
        data['conductance'][:, 2] = 0
    elif case in ('sealed', 'empty'):
        data['opening'][:] = 0
        data['inv_mass'][:, 3] = 2
        data['velocity'][:, 3, 2] = .25
        data['valid'][:, -1] = False
    else:
        rng = np.random.default_rng(184 + count)
        if case == 'deform':
            data['timestep'] = np.float32(.09)
        data['one_way'][:] = [False, True, True, False]
        for name, low, high in [('inventory', 0, 5), ('conductance', 0, 12), ('opening', 0, 1),
                                ('velocity', -.2, .2), ('acceleration', -.4, .4), ('inv_mass', .1, 1),
                                ('external_pressure', .5, 2)]:
            data[name][:] = rng.uniform(low, high, data[name].shape)
        data['position'] += rng.uniform(-.05, .05, data['position'].shape).astype(np.float32)
        data['inv_mass'][::2, 0] = 0
        data['opening'][::3, 1] = 0
        order = rng.permutation(len(data['triangles']))
        for name in ('triangles', 'face_chamber'):
            data[name] = data[name][order]
    return data


def _run(kernel, data, level, folder):
    from nki import _config
    from neuron_sim.runtime.conv import CAPACITY

    count = len(data['position'])
    frame = SimpleNamespace(**data, nenv=count, original_position=data['position'], initial_velocity=data['velocity'],
                            initial_inventory=data['inventory'])
    frame.timestep = np.full((count, 3), data['timestep'])
    frame.one_way = np.tile(data['one_way'], (count, 1))
    batches = []
    for index, args in enumerate(kernel.batches(frame)):
        if level == 'nki':
            outputs = kernel.simulate_batch(*args)
        else:
            artifacts = folder / str(index)
            artifacts.mkdir(parents=True)
            compile_trn2 = compiled.namespace()['compile_trn2']
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                             simulate_compiled=True)
            assert '--target trn2' in (artifacts / 'log-neuron-cc.txt').read_text()
            report = resources(artifacts)
            assert neff and report['neff_bytes'] > 0
            assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
        assert all(tile.shape[:2] == (128, 1) for tile in outputs)
        batches.append(outputs)
    assert len(batches) == (count + 127) // 128
    result = {name: np.concatenate(parts)[:count, 0] for name, parts in
              zip(kernel.output_names, zip(*batches, strict=True), strict=True)}
    if not len(data['valves']):
        result['flow'] = np.empty((count, 0), np.float32)
    return result


def _compare(data, result):
    reference = pbd_chamber_valves(**data)
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for name, target in reference._asdict().items():
        actual = result[name].reshape(target.shape)
        assert actual.dtype == target.dtype == np.float32
        assert np.isfinite(actual).all() and np.isfinite(target).all()
        if name in ('position', 'velocity'):
            np.testing.assert_array_equal(actual[fixed].view(np.uint32), target[fixed].view(np.uint32))
        if name == 'flow':
            inactive = target == 0
            np.testing.assert_array_equal(actual[inactive].view(np.uint32), target[inactive].view(np.uint32))
        if name == 'inventory':
            assert np.all(actual >= 0)
            inactive = (reference.flow == 0).all(axis=1)
            np.testing.assert_array_equal(actual[inactive].view(np.uint32), target[inactive].view(np.uint32))
        expected = target.astype(np.float64)
        scale = abs(expected)
        if name == 'velocity':
            scale = (abs(reference.position.astype(float)) + abs(data['position'])) / data['timestep']
        error = abs(actual - expected)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + scale))
        assert np.all(ratio <= 1), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count', CASES)
def test_valves(level, case, count, tmp_path, monkeypatch):
    from neuron_sim.pbd.shape.pbd_chamber_valves.kernel import build
    from neuron_sim.runtime.conv import CAPACITY

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    data = _frame(case, count)
    kernel = build((data['triangles'], data['face_chamber'], data['position'].shape[1], data['valves']))
    assert kernel.writes == ChamberValveStep._fields
    assert 0 < kernel.sbuf_peak <= CAPACITY
    result = _run(kernel, data, level, tmp_path / 'first')
    _compare(data, result)
    if case == 'switch':
        assert np.all(result['flow'] != 0)
        data['opening'].fill(0)
        result = _run(kernel, data, level, tmp_path / 'closed')
        _compare(data, result)
        np.testing.assert_array_equal(result['flow'], 0.)
