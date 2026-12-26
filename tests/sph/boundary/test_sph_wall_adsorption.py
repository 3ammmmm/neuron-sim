"""Independent directed mass ledger and exact wall competition cases.

Run both backends from raw, unbudgeted particle and wall fields.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.boundary.sph_wall_adsorption import reference
from neuron_sim.sph.boundary.sph_wall_adsorption.reference import run
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def scene(dtype, fractions, inventory):
    field = np.array([fractions], dtype)
    stock = np.array([inventory], dtype)
    return dict(pos=np.zeros((*field.shape, 3), dtype), mass=np.ones_like(field), concentration=field,
                valid=np.ones_like(field, bool), boundary_pos=np.zeros((*stock.shape, 3), dtype),
                boundary_valid=np.ones_like(stock, bool), wall_id=np.arange(len(inventory))[None],
                inventory=stock, capacity=np.ones_like(stock), smoothing_length=1.,
                adsorption_rate=1., desorption_rate=1., dt=1.)


def ledger(pos, mass, concentration, valid, boundary_pos, boundary_valid, wall_id,
           inventory, capacity, smoothing_length, adsorption_rate, desorption_rate, dt):
    count = mass.shape[1]
    field = concentration.astype(float)
    walls = inventory.astype(float)
    steps = np.broadcast_to(dt, (len(pos),)).astype(float)
    net = np.zeros((len(pos), count + walls.shape[1]))
    gross = np.zeros_like(net)
    rows = []
    for env in range(len(pos)):
        carrier = mass[env].astype(float)
        stock = np.r_[carrier * field[env], walls[env]]
        space = np.r_[carrier, capacity[env]] - stock
        edges = []
        for particle in np.flatnonzero(valid[env]):
            if not 0 < carrier[particle] < np.inf:
                continue
            for sample in np.flatnonzero(boundary_valid[env]):
                delta = pos[env, particle].astype(float) - boundary_pos[env, sample]
                squared = sum(value**2 for value in delta)
                if not squared < smoothing_length**2:
                    continue
                node = count + wall_id[env, sample]
                fraction = field[env, particle]
                uptake = adsorption_rate * space[node] * fraction
                loss = desorption_rate * stock[node] * (1 - fraction)
                weight = ((smoothing_length**2 - squared) / smoothing_length**2)**3
                demand = steps[env] * weight * abs(uptake - loss)
                source, target = (particle, node) if uptake >= loss else (node, particle)
                edges.append((particle, sample, source, target, demand))
        row = []
        for particle, sample, source, target, demand in edges:
            outgoing = sum(edge[-1] for edge in edges if edge[2] == source)
            incoming = sum(edge[-1] for edge in edges if edge[3] == target)
            sent = min(demand, demand * stock[source] / outgoing, demand * space[target] / incoming) if demand else 0.
            net[env, source] -= sent
            net[env, target] += sent
            gross[env, source] += sent
            gross[env, target] += sent
            row.append((particle, sample, sent if source == particle else -sent))
        rows.append(row)
        for particle in np.flatnonzero(net[env, :count]):
            field[env, particle] = (stock[particle] + net[env, particle]) / carrier[particle]
        walls[env] += net[env, count:]
    pairs = np.full((len(pos), max(map(len, rows), default=0), 2), -1, np.int32)
    transfers = np.zeros(pairs.shape)
    for env, row in enumerate(rows):
        for slot, (particle, sample, amount) in enumerate(row):
            pairs[env, slot] = particle, sample
            transfers[env, slot] = -amount, amount
    duration = np.where(steps > 0, steps, 1)[:, None]
    expected = dict(concentration=field, inventory=walls, pair_exchange=transfers, exchange=net[:, :count],
                    wall_exchange=net[:, count:], wall_flux=net[:, count:] / duration)
    return pairs, expected, dict(exchange=gross[:, :count], wall_exchange=gross[:, count:],
                                 wall_flux=gross[:, count:] / duration)


def compare(name, actual, expected, dtype, scale=None, steps=1):
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(dtype).eps * steps * (1 + (abs(expected) if scale is None else scale))
    ratio = np.max(abs(actual.astype(float) - expected) / bound, initial=0.)
    assert ratio <= 1


def total(data, mass):
    return (mass.astype(float) * data['concentration']).sum(axis=1) + data['inventory'].sum(axis=1, dtype=float)


def check(data):
    dtype = data['pos'].dtype
    pairs, expected, scales = ledger(**data)
    before = total(data, data['mass'])
    snapshot = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    result = run(**data)
    for key, value in snapshot.items():
        np.testing.assert_array_equal(data[key], value)
    np.testing.assert_array_equal(result['pair'], pairs, strict=True)
    np.testing.assert_array_equal(result['pair_valid'], pairs[..., 0] >= 0, strict=True)
    for key, target in expected.items():
        actual = result[key]
        assert actual.dtype == dtype
        compare(key, actual, target, dtype, scales.get(key))
        if key in scales or key == 'pair_exchange':
            assert np.all(actual[scales.get(key, target) == 0] == 0)
    for key, amount, limit in [('concentration', 'exchange', 1), ('inventory', 'wall_exchange', data['capacity'])]:
        unchanged = scales[amount] == 0
        np.testing.assert_array_equal(result[key][unchanged], data[key][unchanged])
        assert np.all((result[key] >= 0) & (result[key] <= limit))
    np.testing.assert_array_equal(result['pair_exchange'][..., 0], -result['pair_exchange'][..., 1])
    compare('balance', total(result, data['mass']), before, dtype, 2 * before)
    return result


@pytest.mark.parametrize('release', [False, True])
def test_shared_wall(dtype, release):
    data = scene(dtype, [0, 0] if release else [1, 1], [0.25 if release else 0.75])
    result = check(data)
    np.testing.assert_array_equal(result['exchange'], [[0.125 if release else -0.125] * 2])
    np.testing.assert_array_equal(result['inventory'], [[0 if release else 1]])


@pytest.mark.parametrize('release', [False, True])
def test_shared_particle(dtype, release):
    data = scene(dtype, [0.75 if release else 0.25], [1, 1] if release else [0, 0])
    result = check(data)
    np.testing.assert_array_equal(result['wall_exchange'], [[-0.125 if release else 0.125] * 2])
    np.testing.assert_array_equal(result['concentration'], [[1 if release else 0]])


def test_opposing_requests_use_old_budgets(dtype):
    data = scene(dtype, [0.25], [0, 1])
    data['dt'] = 4.
    result = check(data)
    np.testing.assert_array_equal(result['wall_exchange'], [[0.25, -0.75]])
    np.testing.assert_array_equal(result['concentration'], [[0.75]])
    data['wall_id'] = data['wall_id'][:, ::-1]
    swapped = check(data)
    for key in ('inventory', 'wall_flux', 'concentration'):
        np.testing.assert_array_equal(swapped[key], result[key])


def test_samples_share_inventory(dtype):
    data = scene(dtype, [1], [0.75, 0])
    data['wall_id'][:] = 0
    result = check(data)
    np.testing.assert_array_equal(result['wall_exchange'], [[0.25, 0]])
    np.testing.assert_array_equal(result['pair_exchange'][0, :, 1], [0.125, 0.125])


def test_both_limits_and_particle_order(dtype):
    data = scene(dtype, [1, 1], [0, 0.5])
    data['mass'][0] = [0.375, 2]
    result = check(data)
    np.testing.assert_array_equal(result['pair_exchange'][0, :, 1], [0.25, 0.125, 0.5, 0.25])
    data['mass'] = data['mass'][:, ::-1]
    swapped = check(data)
    np.testing.assert_array_equal(swapped['inventory'], result['inventory'])
    np.testing.assert_array_equal(swapped['concentration'], result['concentration'][:, ::-1])


def test_weight_mass_and_motion(dtype):
    data = scene(dtype, [1], [0])
    data['mass'][:] = 2
    data['dt'] = 0.5
    data['boundary_pos'][0, 0, 1] = 0.5
    result = check(data)
    np.testing.assert_array_equal(result['wall_flux'], [[27 / 64]])
    np.testing.assert_array_equal(result['concentration'], [[1 - 27 / 256]])
    data.update(concentration=result['concentration'], inventory=result['inventory'])
    data['pos'][0, 0, 1] = -0.5
    assert check(data)['pair'].shape == (1, 0, 2)
    data['boundary_pos'][:] = data['pos']
    data['adsorption_rate'] = 0.
    assert check(data)['wall_flux'][0, 0] < 0


@pytest.mark.parametrize('case', ['empty', 'no_wall', 'inactive', 'zero_step', 'saturated', 'equilibrium', 'zero_cap'])
def test_no_exchange(dtype, case):
    data = scene(dtype, [] if case == 'empty' else [0.5], [] if case == 'no_wall' else [0.25])
    if case == 'inactive':
        data['boundary_valid'][:] = False
        data['wall_id'][:] = -1
    elif case == 'zero_step':
        data['dt'] = 0.
    elif case == 'saturated':
        data['inventory'][:] = 1
        data['desorption_rate'] = 0.
    elif case == 'equilibrium':
        data['desorption_rate'] = 3.
    elif case == 'zero_cap':
        data['inventory'][:] = data['capacity'][:] = 0
    assert not check(data)['wall_flux'].any()


@pytest.mark.parametrize('envs', [1, 7, 129])
def test_dynamic_batch(dtype, envs):
    rng = np.random.default_rng(5300 + envs)
    particles = (envs, 6)
    samples = (envs, 5)
    capacity = rng.uniform(0.25, 2, (envs, 3)).astype(dtype)
    data = dict(pos=rng.uniform(-1, 1, (*particles, 3)).astype(dtype),
                mass=rng.uniform(0.5, 2, particles).astype(dtype),
                concentration=rng.random(particles).astype(dtype), valid=rng.random(particles) > 0.1,
                boundary_pos=rng.uniform(-1, 1, (*samples, 3)).astype(dtype), boundary_valid=rng.random(samples) > 0.1,
                wall_id=rng.integers(3, size=samples), capacity=capacity,
                inventory=capacity * rng.random(capacity.shape).astype(dtype),
                smoothing_length=1.25, adsorption_rate=2., desorption_rate=1.5,
                dt=rng.choice([0.25, 0.5, 2.], envs).astype(dtype))
    if envs > 1:
        data['valid'][0] = False
        data['dt'][1] = 0
        data['mass'][2, 1] = 0
        data['pos'][3, 0] = np.nan
        data['boundary_pos'][4, 2] = np.inf
    initial = total(data, data['mass'])
    for iteration in range(1, 5):
        delta = data['pos'][:, :, None].astype(float) - data['boundary_pos'][:, None]
        squared = np.sum(delta**2, axis=-1)
        eligible = data['valid'][:, :, None] & data['boundary_valid'][:, None] & np.isfinite(squared)
        eligible &= data['mass'][:, :, None] > 0
        cutoff = data['smoothing_length']**2
        near = np.count_nonzero(abs(squared[eligible] - cutoff) < 16 * np.finfo(dtype).eps * (cutoff + 1))
        assert 100 * near <= eligible.sum()
        result = check(data)
        compare('cumulative', total(result, data['mass']), initial, dtype, 2 * initial, iteration)
        data.update(concentration=result['concentration'], inventory=result['inventory'])
        data['pos'] += rng.uniform(-0.25, 0.25, data['pos'].shape).astype(dtype)
        data['boundary_pos'] *= -1


@pytest.mark.parametrize('key,value', [('inventory', 2), ('concentration', -1), ('wall_id', 1), ('capacity', np.nan)])
def test_invalid_state(dtype, key, value):
    data = scene(dtype, [0.5], [0.25])
    data[key][:] = value
    with pytest.raises(ValueError):
        run(**data)


EPS = 16 * np.finfo(np.float32).eps


def _scene(case, nenv):
    def batch(values, dtype=np.float32):
        return np.repeat(np.asarray(values, dtype)[None], nenv, axis=0)

    pos = np.zeros((nenv, 3, 3), np.float32)
    boundary = np.zeros((nenv, 4, 3), np.float32)
    mass = batch([.125, 3., 5.])
    field = batch([.75, .875, .125])
    stock = batch([.25, .75])
    capacity = batch([1., 1.])
    ids = batch([0, 1, 0, 1], np.int32)
    valid = batch([1, 1, 1], bool)
    enabled = batch([1, 1, 1, 1], bool)
    dt = np.full(nenv, 2., np.float32)
    radius, attach, release = 1., 1., 1.
    if case == 'saturated':
        stock[:] = capacity
        field[:] = [0., .25, .5]
    elif case == 'empty':
        boundary[:, :, 1] = 2.
    elif case == 'opposed':
        field[:] = [.5, .125, .875]
        stock[:] = [.125, .875]
        dt[:] = 4.
    elif case == 'permuted':
        pos[:, :, 0] = [.125, .375, .625]
        boundary[:, :, 2] = [.6, .2, .4, .1]
        for array in (pos, mass, field, valid):
            array[1::2] = array[1::2, [2, 0, 1]]
        for array in (boundary, enabled, ids):
            array[1::2] = array[1::2, [3, 2, 0, 1]]
    elif case == 'dynamic':
        rng = np.random.default_rng(153)
        radius, attach, release = 1.125, 1.75, .625
        pos[:] = rng.uniform(-.55, .55, pos.shape)
        boundary[:] = rng.uniform(-.6, .6, boundary.shape)
        ids[:] = rng.integers(0, 2, ids.shape)
        field[:] = rng.random(field.shape)
        stock[:] = rng.random(stock.shape)
        capacity[:] = stock + rng.uniform(0., 1.5, stock.shape)
        dt[:] = rng.uniform(.125, 3., nenv)
        dt[::9] = 0
        valid[::7, 1] = False
        enabled[::3, 2] = False
        ids[::3, 2] = -1
        mass[::4, 2] = 0.
        pos[-1, 0] = boundary[-1, 0]
    return dict(pos=pos, mass=mass, concentration=field, valid=valid, boundary_pos=boundary, boundary_valid=enabled,
                wall_id=ids, inventory=stock, capacity=capacity, smoothing_length=radius, adsorption_rate=attach,
                desorption_rate=release, dt=dt)


def _simulate(inputs):
    from neuron_sim.sph.boundary.sph_wall_adsorption import kernel as device
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        return device.run(**inputs)


def _compiled(inputs, folder, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.boundary.sph_wall_adsorption import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled.fresh()
    data, sizes = device._pack(**inputs)
    kernel = device.build(*sizes)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    chunks = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = compiler.instruction_counts(artifacts)
        assert stats['TENSOR_REDUCE'] and stats['COPY_PREDICATED']
        chunks.append(outputs)
    assert len(chunks) == (data.nenv + 127) // 128
    return device._unpack(chunks, data.nenv, sizes)


def _check(inputs, actual, expected):
    assert actual.keys() == expected.keys()
    for name in ('pair', 'pair_valid'):
        np.testing.assert_array_equal(actual[name], expected[name], strict=True)
    for name in ('pair_exchange', 'exchange', 'wall_exchange', 'wall_flux', 'concentration', 'inventory'):
        result, target = actual[name], expected[name]
        assert result.shape == target.shape and result.dtype == target.dtype == np.float32
        target = target.astype(np.float64)
        ratio = abs(result - target) / (EPS * (abs(target) + 1))
        assert ratio.max(initial=0.) <= 1
    pair = actual['pair_exchange']
    np.testing.assert_array_equal(pair[..., 0], -pair[..., 1])
    np.testing.assert_array_equal(pair[~actual['pair_valid']], 0.)
    for name in ('concentration', 'inventory'):
        upper = 1. if name == 'concentration' else inputs['capacity']
        assert np.all((actual[name] >= 0.) & (actual[name] <= upper))
    mass = inputs['mass'].astype(float)
    before = (mass * inputs['concentration']).sum(1) + inputs['inventory'].sum(1, dtype=float)
    after = (mass * actual['concentration']).sum(1) + actual['inventory'].sum(1, dtype=float)
    assert np.all(abs(after - before) <= EPS * (before + 1))
    idle = ~expected['pair_valid'].any(1) | (inputs['dt'] == 0)
    for name in ('concentration', 'inventory'):
        np.testing.assert_array_equal(actual[name][idle], inputs[name][idle])
    for name in ('exchange', 'wall_exchange', 'wall_flux'):
        np.testing.assert_array_equal(actual[name][idle], 0.)
    inactive = ~inputs['valid'] | (inputs['mass'] <= 0.)
    np.testing.assert_array_equal(actual['exchange'][inactive], 0.)
    np.testing.assert_array_equal(actual['concentration'][inactive], inputs['concentration'][inactive])


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv', [('competition', 1), ('saturated', 7), ('empty', 7), ('opposed', 1),
                                       ('permuted', 7), ('dynamic', 129)])
def test_exchange(case, nenv, backend, tmp_path, monkeypatch):
    inputs = _scene(case, nenv)
    expected = reference.run(**inputs)
    actual = _simulate(inputs) if backend == 'nki' else _compiled(inputs, tmp_path, monkeypatch)
    _check(inputs, actual, expected)
    if case == 'permuted':
        for name in ('concentration', 'exchange'):
            np.testing.assert_allclose(actual[name][1], actual[name][0, [2, 0, 1]], atol=EPS, rtol=EPS)
        for name in ('inventory', 'wall_exchange', 'wall_flux'):
            np.testing.assert_allclose(actual[name][1], actual[name][0], atol=EPS, rtol=EPS)
    if case == 'opposed':
        inputs.update(concentration=actual['concentration'], inventory=actual['inventory'])
        inputs['boundary_pos'][:, 1, 0] = 1.5
        expected = reference.run(**inputs)
        actual = _simulate(inputs) if backend == 'nki' else _compiled(inputs, tmp_path / 'next', monkeypatch)
        _check(inputs, actual, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('empty', ['particles', 'samples', 'walls'])
def test_zero_capacity_axes(empty):
    inputs = _scene('competition', 7)
    names = {'particles': ('pos', 'valid', 'mass', 'concentration'),
             'samples': ('boundary_pos', 'boundary_valid', 'wall_id'), 'walls': ('inventory', 'capacity')}
    if empty == 'walls':
        inputs['boundary_valid'][:] = False
    for name in names[empty]:
        inputs[name] = inputs[name][:, :0]
    _check(inputs, _simulate(inputs), reference.run(**inputs))


@pytest.mark.simulator
def test_two_limits_closed_form():
    inputs = _scene('competition', 1)
    inputs['valid'][0, 2] = False
    inputs['boundary_valid'][0, 2:] = False
    inputs['concentration'][:] = 1.
    inputs['inventory'][:] = [0., .5]
    inputs['mass'][:] = [.375, 2., 1.]
    inputs['dt'] = 1.
    result = _simulate(inputs)
    np.testing.assert_allclose(result['pair_exchange'][0, :, 1], [.25, .125, .5, .25], atol=EPS, rtol=EPS)
    np.testing.assert_allclose(result['concentration'], [[0., .625, 1.]], atol=EPS, rtol=EPS)
    np.testing.assert_allclose(result['inventory'], [[.75, .875]], atol=EPS, rtol=EPS)
