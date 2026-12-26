"""Independent edge budgets and directed neighbor sums for the diffusive SPH interface.

Compare all fields across changing runtime inputs and frame boundaries.
"""

import inspect
import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.boundary.sph_diffusive_interface import static as declaration
from neuron_sim.sph.boundary.sph_diffusive_interface.reference import BINDING, sph_diffusive_interface
from tests.support import compiled

both = pytest.mark.parametrize('dtype', [np.float32, np.float64])


def scene(dtype, count=1):
    pos = np.tile(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype), (count, 1, 1))
    mass = np.tile(np.array([1, 2, 1.5, 0.75], dtype), (count, 1))
    pair = np.tile([[1, 0], [0, 2], [3, 0], [2, 1], [3, 2], [1, 3]], (count, 1, 1))
    fraction = np.tile(np.array([0.125, 0.875, 0.5, 0.25], dtype), (count, 1))
    fraction[1::2] = 1 - fraction[1::2]
    return dict(pos=pos, vel=pos / 8 - 0.125, mass=mass, density=1 + mass / 2,
                material=np.tile([0, 1, 1, 0], (count, 1)), temperature=pos[..., 2] - pos[..., 1] / 2,
                concentration=fraction, smoothing_length=2, diffusivity=0.25,
                tension=np.linspace(1, 2, count, dtype=dtype), temperature_slope=-0.25,
                concentration_slope=0.5, dt=np.linspace(0.125, 0.25, count, dtype=dtype),
                valid=np.ones(mass.shape, bool), pair=pair, pair_valid=np.ones(pair.shape[:2], bool),
                gradient_threshold=0.001)


def reference(data, row):
    def field(name):
        return data[name][row].astype(float)

    def scalar(name):
        return float(np.broadcast_to(np.asarray(data[name], data['pos'].dtype), (len(data['pos']),))[row])

    pos, vel, mass, density, old, temp = map(field, ('pos', 'vel', 'mass', 'density', 'concentration', 'temperature'))
    radius, step, diffusion = map(scalar, ('smoothing_length', 'dt', 'diffusivity'))
    base, thermal, solutal = map(scalar, ('tension', 'temperature_slope', 'concentration_slope'))
    phase = field('material')
    volume = mass / density
    edges = []
    neighbors = [[] for _ in mass]
    outgoing = np.zeros_like(mass)
    incoming = np.zeros_like(mass)
    pair_exchange = np.zeros(data['pair'][row].shape)
    for slot in np.flatnonzero(data['pair_valid'][row]):
        left, right = data['pair'][row, slot]
        if not (data['valid'][row, left] and data['valid'][row, right]):
            continue
        distance = math.dist(pos[left], pos[right])
        if not 0 < distance < radius:
            continue
        derivative = 945 * (radius**2 - distance**2)**2 / (32 * math.pi * radius**9)
        vector = derivative * (pos[right] - pos[left])
        neighbors[left].append((right, vector))
        neighbors[right].append((left, -vector))
        donor, receiver = sorted((left, right), key=old.__getitem__, reverse=True)
        weight = (volume[left] * mass[right] + volume[right] * mass[left]) / 2
        demand = step * diffusion * weight * 45 * (radius - distance) / (math.pi * radius**6)
        demand *= old[donor] - old[receiver]
        outgoing[donor] += demand
        incoming[receiver] += demand
        edges.append((slot, left, right, donor, receiver, demand, math.hypot(*vector)))

    exchange = np.zeros_like(mass)
    for slot, left, _, donor, receiver, demand, _ in edges:
        if demand:
            give = mass[donor] * old[donor] / outgoing[donor]
            take = mass[receiver] * (1 - old[receiver]) / incoming[receiver]
            amount = demand * min(1, give, take)
            exchange[donor] -= amount
            exchange[receiver] += amount
            pair_exchange[slot] = [-amount, amount] if donor == left else [amount, -amount]
    inventory = mass * old + exchange
    fraction = inventory / mass
    gradient = np.zeros_like(pos)
    normal = np.zeros_like(pos)
    traction = np.zeros_like(pos)
    interface = np.zeros(len(mass), bool)
    sigma = base + thermal * temp + solutal * fraction
    for center, adjacent in enumerate(neighbors):
        stress = np.zeros(3)
        for other, vector in adjacent:
            gradient[center] += volume[other] * (fraction[other] - fraction[center]) * vector
            stress += volume[other] * (sigma[other] - sigma[center]) * vector
        magnitude = math.hypot(*gradient[center])
        if magnitude > scalar('gradient_threshold'):
            interface[center] = True
            normal[center] = gradient[center] / magnitude
            traction[center] = np.cross(normal[center], np.cross(stress, normal[center]))
    curvature = np.zeros_like(mass)
    for center, adjacent in enumerate(neighbors):
        for other, vector in adjacent:
            if interface[center] and interface[other]:
                curvature[center] -= volume[other] * np.dot(normal[other] - normal[center], vector)
    pair_force = np.zeros((*pair_exchange.shape, 3))
    force = np.zeros_like(pos)
    for slot, left, right, _, _, _, derivative in edges:
        if not (interface[left] and interface[right]) or phase[left] == phase[right]:
            continue
        axis = (normal[left] + normal[right]) / 2
        shear = (traction[left] + traction[right]) / 2
        pressure = (sigma[left] * curvature[left] + sigma[right] * curvature[right]) / 2
        load = pressure * axis + np.cross(axis, np.cross(shear, axis))
        load *= volume[left] * volume[right] * derivative
        for end, particle in enumerate((left, right)):
            pair_force[slot, end] = load if phase[particle] == 0 else -load
            force[particle] += pair_force[slot, end]
    return dict(concentration=fraction, inventory=inventory, pair_exchange=pair_exchange, exchange=exchange,
                gradient=gradient, interface=interface, normal=normal, curvature=curvature, surface_tension=sigma,
                traction=traction, pair_force=pair_force, force=force, impulse=step * force,
                vel=vel + step * force / mass[:, None])


def check(actual, expected, dtype, scale=None, steps=1):
    size = np.abs(expected) if scale is None else scale
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * steps * (1 + size))
    assert np.all(ratio <= 1), ratio
    return ratio.max(initial=0)


def reference_batch(data):
    rows = [reference(data, row) for row in range(len(data['pos']))]
    return {key: np.stack([row[key] for row in rows]) for key in rows[0]}


def verify(data, steps=1, prior=None):
    dtype = data['pos'].dtype
    expected = reference_batch(data if prior is None else dict(data, concentration=prior['concentration'], vel=prior['vel']))
    before = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    result = sph_diffusive_interface(**data)
    for key, value in before.items():
        np.testing.assert_array_equal(data[key], value)
    assert tuple(result) == BINDING.writes
    assert expected.keys() == result.keys()
    threshold = dtype.type(data['gradient_threshold'])
    margin = abs(np.linalg.norm(expected['gradient'], axis=-1) - threshold)
    near = np.count_nonzero(margin < 16 * np.finfo(dtype).eps * (1 + threshold))
    assert near <= 0.01 * margin.size
    ratios = []
    for key, actual in result.items():
        assert actual.shape == expected[key].shape
        if key == 'interface':
            assert actual.dtype == bool
            np.testing.assert_array_equal(actual, expected[key])
        else:
            assert actual.dtype == dtype
            ratios.append(check(actual, expected[key], dtype, steps=steps))
    for key in ('pair_exchange', 'pair_force'):
        np.testing.assert_array_equal(result[key][:, :, 0], -result[key][:, :, 1])
    mass = data['mass'].astype(float)
    inventory = mass * data['concentration']
    momentum = mass[..., None] * data['vel']
    for old, new, terms in ((inventory, mass * result['concentration'], expected['inventory']),
                            (momentum, mass[..., None] * result['vel'], mass[..., None] * expected['vel'])):
        scale = (abs(old) + abs(terms)).sum(axis=1)
        ratios.append(check((new - old).sum(axis=1), 0, dtype, scale, steps))
    return result


def test_binding():
    assert BINDING is declaration.BINDING and declaration.STAGES == ()
    assert BINDING.segment == sph_diffusive_interface.__name__
    assert BINDING.reads == tuple(inspect.signature(sph_diffusive_interface).parameters)


@both
@pytest.mark.parametrize('count', [1, 7, 129])
def test_after_commit(dtype, count):
    data = scene(dtype, count)
    data['pair_valid'][1::3, 2] = False
    result = verify(data)
    assert np.any(result['exchange']) and np.any(result['force'])
    assert np.any(result['vel'] != data['vel'])


@both
def test_two_frames(dtype):
    data = scene(dtype, 7)
    prior = reference_batch(data)
    first = verify(data)
    data.update(concentration=first['concentration'], vel=first['vel'])
    data['pair'] = data['pair'][:, ::-1, ::-1]
    second = verify(data, 2, prior)
    assert np.any(second['normal'] != first['normal'])


@both
@pytest.mark.parametrize('mode', ['uniform', 'threshold', 'diffusion', 'capillary', 'zero_step', 'empty', 'same_phase'])
def test_channels(dtype, mode):
    data = scene(dtype)
    if mode == 'uniform':
        data['concentration'].fill(0.5)
    elif mode == 'threshold':
        data['gradient_threshold'] = 1
    elif mode == 'diffusion':
        data['diffusivity'] = 0
    elif mode == 'capillary':
        data.update(tension=0, temperature_slope=0, concentration_slope=0)
    elif mode == 'zero_step':
        data['dt'] = 0
    elif mode == 'empty':
        data['pair'] = data['pair'][:, :0]
        data['pair_valid'] = data['pair_valid'][:, :0]
    else:
        data['material'].fill(1)
    result = verify(data)
    if mode in ('uniform', 'threshold', 'empty'):
        for key in ('interface', 'normal', 'traction', 'curvature'):
            np.testing.assert_array_equal(result[key], 0)
    if mode in ('uniform', 'diffusion', 'zero_step', 'empty'):
        np.testing.assert_array_equal(result['concentration'], data['concentration'])
        np.testing.assert_array_equal(result['pair_exchange'], 0)
    else:
        assert np.any(result['exchange'])
    if mode not in ('diffusion', 'zero_step'):
        np.testing.assert_array_equal(result['pair_force'], 0)
    else:
        assert np.any(result['force'])
    if mode != 'diffusion':
        np.testing.assert_array_equal(result['vel'], data['vel'])


@both
def test_interface_lost_after_diffusion(dtype):
    data = scene(dtype)
    data.update(diffusivity=4, gradient_threshold=0.06)
    old = reference(dict(data, diffusivity=0), 0)
    np.testing.assert_array_equal(old['interface'], [True, True, False, True])
    assert np.any(old['pair_force'][5])
    result = verify(data)
    np.testing.assert_array_equal(result['interface'][0], [True, True, False, False])
    np.testing.assert_array_equal(result['pair_force'][0, 1:], 0)
    assert np.any(result['pair_force'][0, 0])
    assert np.all(result['pair_exchange'][0, :, 0] != 0)


@both
def test_reverse(dtype):
    data = scene(dtype)
    data.update(temperature_slope=0, concentration_slope=0)
    forward = verify(data)
    data['concentration'] = 1 - data['concentration']
    backward = verify(data)
    for key in ('exchange', 'normal', 'curvature'):
        check(backward[key], -forward[key].astype(float), dtype)
    check(backward['force'], forward['force'].astype(float), dtype)
    data['material'] = 1 - data['material']
    relabeled = verify(data)
    np.testing.assert_array_equal(relabeled['force'], -backward['force'])
    assert np.any(forward['force'])


@both
def test_budget(dtype):
    data = scene(dtype)
    data.update(diffusivity=100)
    data['concentration'][:] = [1, 0, 0.25, 0.75]
    result = verify(data)
    assert np.all((result['concentration'] >= 0) & (result['concentration'] <= 1))
    assert np.any(abs(result['exchange']) > 0.5)


@both
def test_padding_and_support(dtype):
    data = scene(dtype)
    data['pos'][0, 1] = 0
    data['pos'][0, 2] *= 2
    data['pair_valid'][0, 3] = False
    data['pair'][0, 3] = [-5, 99]
    result = verify(data)
    np.testing.assert_array_equal(result['pair_exchange'][0, [0, 1, 3, 4]], 0)
    data['valid'][0, 3] = False
    data['pos'][0, 3] = np.nan
    data['concentration'][0, 3] = np.nan
    with np.errstate(all='raise'):
        result = sph_diffusive_interface(**data)
    np.testing.assert_array_equal(result['concentration'], data['concentration'])
    np.testing.assert_array_equal(result['vel'], data['vel'])
    assert result['inventory'][0, 3] == 0
    for key in ('gradient', 'pair_exchange', 'force'):
        np.testing.assert_array_equal(result[key], 0)


@both
@pytest.mark.parametrize('ends', [(1, 0), (0, 1)])
def test_duplicate(dtype, ends):
    data = scene(dtype)
    data['pair'][0, -1] = ends
    with pytest.raises(ValueError, match='duplicate'):
        sph_diffusive_interface(**data)
    data['pair_valid'][0, -1] = False
    verify(data)


LIMIT = 16 * np.finfo(np.float32).eps


def _scene(case):
    size = {'unequal': 1, 'tail': 137, 'invalid': 15}.get(case, 7)
    rng = np.random.default_rng(167)
    pos = np.tile(np.array([[0, 0, 0], [.8, 0, 0], [0, .7, .2], [.9, .75, -.1]], np.float32), (size, 1, 1))
    pos += rng.uniform(-.03, .03, pos.shape).astype(np.float32)
    mass = rng.uniform(.55, 1.55, pos.shape[:2]).astype(np.float32)
    pair = np.tile(np.array([[0, 1], [2, 0], [1, 3], [3, 2], [0, 3], [1, 2]], np.int32), (size, 1, 1))
    data = dict(pos=pos, vel=rng.uniform(-.2, .2, pos.shape).astype(np.float32), mass=mass,
                density=rng.uniform(.8, 1.4, mass.shape).astype(np.float32), material=np.tile([0, 1, 0, 1], (size, 1)),
                temperature=pos[..., 1] - .3 * pos[..., 0],
                concentration=np.tile(np.array([.12, .74, .35, .91], np.float32), (size, 1)),
                smoothing_length=1.75, diffusivity=.7, tension=.18,
                temperature_slope=np.linspace(-.12, .15, size, dtype=np.float32), concentration_slope=.14,
                dt=np.linspace(.08, .2, size, dtype=np.float32), valid=np.ones_like(mass, bool), pair=pair,
                pair_valid=np.ones(pair.shape[:2], bool), gradient_threshold=.005)
    if case == 'reverse':
        data['concentration'] = 1 - data['concentration']
        data['diffusivity'] = 25.
    elif case == 'uniform':
        data['concentration'].fill(.5)
    elif case == 'threshold':
        data['gradient_threshold'] = .25
    elif case == 'frozen':
        data['diffusivity'] = 0.
    elif case == 'invalid':
        data['pair_valid'][:, 0] = False
        pair[:, 0] = [-99, 12345]
        data['valid'][::3, 2] = False
        pos[::3, 2] = np.nan
        data['temperature'][1::3, 1] = np.inf
        data['concentration'][2::3, 3] = np.nan
        mass[0, 0] = -1
        data['density'][1, 2] = 0
        data['vel'][2, 0, 1] = np.nan
    elif case == 'support':
        pos[::2, 1] = pos[::2, 0]
        pos[1::2, 3] += 3
        pos[0, 0] = pos[0, 1] = 0
        pos[0, 2] = [1.75, 0, 0]
    elif case == 'tail':
        pair[::2] = pair[::2, ::-1, ::-1].copy()
        data['pair_valid'][::3, 2:4] = False
        data['material'][1::4] = 1
        data['dt'][::5] = 0
    return data


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.boundary.sph_diffusive_interface import kernel as device

    result = device.build(nparticle=4, nslot=6)
    assert device.BINDING is BINDING
    assert result.reads == BINDING.reads and result.writes == BINDING.writes
    assert 0 < result.sbuf_peak <= _conv.CAPACITY
    return result


def _check(actual, expected, data):
    assert tuple(actual) == BINDING.writes
    distance = np.abs(np.linalg.norm(expected['gradient'], axis=-1) - data['gradient_threshold'])
    near = np.count_nonzero(distance < LIMIT * (1 + data['gradient_threshold']))
    assert near <= .01 * distance.size
    worst = (0., '', 0)
    for name, ref in expected.items():
        value = actual[name]
        assert value.shape == ref.shape and value.dtype == ref.dtype
        if name == 'interface':
            np.testing.assert_array_equal(value, ref)
            continue
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(value[~finite], ref[~finite])
        error = np.zeros(ref.shape, np.float64)
        error[finite] = np.abs(value[finite].astype(np.float64) - ref[finite]) / (1 + np.abs(ref[finite].astype(float)))
        ratio = error / LIMIT
        row = np.unravel_index(ratio.argmax(), ratio.shape)[0]
        worst = max(worst, (float(ratio.max()), name, int(row)))
        assert ratio.max() <= 1, (name, row, ratio.max(), value[row], ref[row])
    fixed = [('vel', ~np.any(expected['impulse'], axis=-1)), ('concentration', expected['exchange'] == 0)]
    for name, unchanged in fixed:
        np.testing.assert_array_equal(actual[name][unchanged].view(np.uint32), data[name][unchanged].view(np.uint32))
    for name in ('pair_force', 'pair_exchange'):
        np.testing.assert_array_equal(actual[name][~data['pair_valid']], 0)
        np.testing.assert_array_equal(actual[name][:, :, 0], -actual[name][:, :, 1])
        silent = ~np.any(expected[name].reshape(*data['pair_valid'].shape, -1), axis=-1)
        np.testing.assert_array_equal(actual[name][silent], 0)
    for name in ('normal', 'traction', 'curvature'):
        np.testing.assert_array_equal(actual[name][~expected['interface']], 0)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['unequal', 'reverse', 'uniform', 'threshold', 'frozen', 'invalid', 'support',
                                  'tail', 'frames'])
def test_step(kernel, level, case, tmp_path, monkeypatch):
    from neuron_sim.sph.boundary.sph_diffusive_interface import kernel as device

    execute = kernel.simulate_batch
    if level == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled.fresh()

        def execute(*args):
            folder = tmp_path / str(len(list(tmp_path.iterdir())))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            return outputs

    def checked_execute(*args):
        outputs = execute(*args)
        mask = outputs[BINDING.writes.index('interface')]
        assert mask.dtype == np.int32 and np.all((mask == 0) | (mask == 1))
        return outputs

    data = _scene(case)
    reference = dict(data)
    for frame in range(2 if case == 'frames' else 1):
        if frame:
            data['pair_valid'][:, 2] = False
            data['diffusivity'] = reference['diffusivity'] = 1.2
        expected = sph_diffusive_interface(**reference)
        actual = device._launch(kernel, device._prepare(**data), checked_execute, 4, 6)
        _check(actual, expected, data)
        for name in ('concentration', 'vel'):
            data[name], reference[name] = actual[name], expected[name]


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['stale', 'one_end', 'disabled'])
def test_nki_reject_fault(monkeypatch, fault):
    from neuron_sim.sph.boundary.sph_diffusive_interface import kernel as device

    data = _scene('unequal')
    data['pair_valid'][:, 2] = False
    expected = sph_diffusive_interface(**data)
    if fault == 'one_end':
        reduce_pairs = device._sum

        def omit_reaction(cx, first, second=None):
            if second is None:
                second = cx.binary('fill', first, 0.)
            return reduce_pairs(cx, first, second)

        monkeypatch.setattr(device, '_sum', omit_reaction)
        field = 'force'
    elif fault == 'stale':
        gather = device._ends

        def stale_gradient(cx, records):
            if records.shape[1] == 1:
                monkeypatch.setattr(device, '_ends', gather)
                records = cx.fields['concentration']
            return gather(cx, records)

        monkeypatch.setattr(device, '_ends', stale_gradient)
        field = 'gradient'
    else:
        diffuse = device._diffuse

        def wrong_ledger(cx, active, inside):
            return diffuse(cx, active, cx.binary('fill', inside, 1.))

        monkeypatch.setattr(device, '_diffuse', wrong_ledger)
        field = 'pair_exchange'
    actual = device.run(**data)
    assert np.any(np.abs(actual[field] - expected[field]) > LIMIT * (1 + np.abs(expected[field])))
    with pytest.raises(AssertionError):
        _check(actual, expected, data)


@pytest.mark.simulator
def test_nki_empty_slots():
    from neuron_sim.sph.boundary.sph_diffusive_interface import kernel as device

    data = _scene('unequal')
    data['pair'] = data['pair'][:, :0]
    data['pair_valid'] = data['pair_valid'][:, :0]
    actual = device.run(**data)
    for name, expected in sph_diffusive_interface(**data).items():
        np.testing.assert_array_equal(actual[name], expected)
