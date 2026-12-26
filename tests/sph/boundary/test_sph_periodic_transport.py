"""Exercise both physical execution paths against the float32 reference."""

from itertools import combinations, product
from math import pi, sqrt
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.boundary.sph_periodic_transport.reference import sph_periodic_transport
from neuron_sim.sph.boundary.sph_periodic_transport.reference import sph_periodic_transport as reference
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_case(dtype, points, axes=(True, True, False), radius=1., nenv=1):
    shape = (nenv, len(points))
    ids = np.arange(len(points))
    pos = np.broadcast_to(np.asarray(points, dtype).reshape(-1, 3), (*shape, 3)).copy()

    def field(values):
        return np.broadcast_to(values, shape).astype(dtype)

    return dict(pos=pos, mass=field(1 + ids % 3 / 2), density=field(2 + ids % 4),
                temperature=field(2 + ids % 5), heat_capacity=field(1 + ids % 4),
                conductivity=field(1 + ids % 3), valid=np.ones(shape, bool),
                concentration=np.stack([field(ids % 3 / 2), field(1 - ids % 4 / 4)], axis=-1),
                origin=np.array([-1, 0, -2], dtype), box_size=np.array([4, 3, 5], dtype),
                periodic=np.array(axes, bool), smoothing_length=dtype(radius),
                dt=dtype(1 / 128), diffusivity=np.array([.25, .5], dtype))


def _reference(data):
    values = {key: np.asarray(value, np.float64) for key, value in data.items()}
    pos = values['pos'].copy()
    mass, density = values['mass'], values['density']
    temp, capacity, cond = values['temperature'], values['heat_capacity'], values['conductivity']
    fraction = values['concentration']
    radius = float(values['smoothing_length'])
    step = np.broadcast_to(values['dt'], (len(pos),))
    low, length = values['origin'], values['box_size']
    images = [length * offset for offset in product(*[(0, -1, 1) if flag else (0,) for flag in data['periodic']])]
    size = mass.shape[1]
    pairs = list(combinations(range(size), 2))
    slots = (len(pos), len(pairs))
    delta = np.zeros((*slots, 3))
    mask = np.zeros(slots, bool)
    count = np.zeros(mass.shape, int)
    watts = np.zeros((*slots, 2))
    amounts = np.zeros((*slots, 2, fraction.shape[-1]))
    net = np.zeros_like(temp)
    change = np.zeros_like(fraction)
    next_temp, next_field = temp.copy(), fraction.copy()
    thresholds = 0
    for env in range(len(pos)):
        live = []
        for particle in range(size):
            key = (env, particle)
            if not data['valid'][key] or min(mass[key], density[key], capacity[key]) <= 0:
                continue
            live.append(particle)
            for axis in np.flatnonzero(data['periodic']):
                coord = pos[key]
                while coord[axis] < low[axis]:
                    coord[axis] += length[axis]
                while coord[axis] >= low[axis] + length[axis]:
                    coord[axis] -= length[axis]
        conduct = np.zeros((size, size))
        request = np.zeros((size, size, fraction.shape[-1]))
        for slot, (first, second) in enumerate(pairs):
            if first not in live or second not in live:
                continue
            left, right = (env, first), (env, second)
            candidates = [pos[left] - (pos[right] + image) for image in images]
            best = min(candidates, key=lambda vector: sum(vector * vector))
            delta[env, slot] = best
            squared = sum(best * best)
            thresholds += abs(squared - radius**2) <= 16 * np.finfo(np.float32).eps * (radius**2 + 1)
            if squared >= radius**2:
                continue
            mask[env, slot] = True
            kernel = (45 / pi / radius**6) * (radius - sqrt(squared))
            for src, dst in ((first, second), (second, first)):
                here, there = (env, src), (env, dst)
                count[here] += 1
                if cond[here] and cond[there]:
                    mean = 2 * cond[here] * cond[there] / (cond[here] + cond[there])
                    volumes = (mass[here] / density[here]) * (mass[there] / density[there])
                    conduct[src, dst] = mean * volumes * kernel
                weight = mass[here] * mass[there] * ((1 / density[here] + 1 / density[there]) / 2)
                request[src, dst] = (step[env] * weight * kernel * values['diffusivity']
                                     * (fraction[there] - fraction[here]))

        def ratio(budget, demand):
            return budget / demand if demand > budget else 1.

        heat = [ratio(capacity[env, src], sum(step[env] * conduct[src])) for src in range(size)]
        for slot, (first, second) in enumerate(pairs):
            if not mask[env, slot]:
                continue
            for end, (src, dst) in enumerate(((first, second), (second, first))):
                key = (env, src)
                power = conduct[src, dst] * min(heat[src], heat[dst]) * (temp[env, dst] - temp[key])
                watts[env, slot, end] = power
                net[key] += power
                for channel, raw in enumerate(request[src, dst]):
                    donor, sink = (src, dst) if raw < 0 else (dst, src)
                    outgoing = sum(max(-value, 0.) for value in request[donor, :, channel])
                    incoming = sum(max(value, 0.) for value in request[sink, :, channel])
                    give = ratio(mass[env, donor] * fraction[env, donor, channel], outgoing)
                    take = ratio(mass[env, sink] * (1 - fraction[env, sink, channel]), incoming)
                    amount = raw * min(give, take)
                    amounts[env, slot, end, channel] = amount
                    change[env, src, channel] += amount
        for src in live:
            key = (env, src)
            next_temp[key] += step[env] * net[key] / capacity[key]
            next_field[key] = np.clip(fraction[key] + change[key] / mass[key], 0, 1)
    if data['pos'].dtype == np.float32:
        assert thresholds * 100 <= mask.size
    return dict(wrapped_pos=pos, displacement=delta, count=count, pair_valid=mask,
                pair=np.broadcast_to(np.asarray(pairs).reshape(-1, 2), (*slots, 2)),
                pair_heat_rate=watts, heat_rate=net, temperature=next_temp, pair_exchange=amounts,
                exchange=change, concentration=next_field,
                cumulative_exchange=values.get('cumulative_exchange', 0) + change)


def reference_check(data):
    expected = _reference(data)
    before = {key: np.copy(value) for key, value in data.items()}
    actual = sph_periodic_transport(**data)
    for key in data:
        np.testing.assert_array_equal(data[key], before[key])
    dtype = data['pos'].dtype
    for key, target in expected.items():
        result = actual[key]
        assert result.shape == target.shape
        if target.dtype.kind != 'f' or key == 'pair':
            assert result.dtype.kind == ('b' if key == 'pair_valid' else 'i')
            np.testing.assert_array_equal(result, target)
            continue
        assert result.dtype == dtype
        if dtype == np.float64:
            np.testing.assert_array_equal(result, target)
        else:
            error = abs(result.astype(float) - target)
            scale = abs(target)
            if key in ('heat_rate', 'exchange'):
                scale = np.zeros_like(target)
                for slot, (left, right) in enumerate(combinations(range(scale.shape[1]), 2)):
                    scale[:, [left, right]] += abs(expected['pair_' + key][:, slot])
            elif key == 'cumulative_exchange':
                scale = abs(data.get(key, 0)) + abs(expected['exchange'])
            ratio = error / (16 * np.finfo(dtype).eps * (scale + 1))
            assert np.all(ratio <= 1), key
    for key in ('pair_heat_rate', 'pair_exchange'):
        np.testing.assert_array_equal(actual[key][:, :, 0], -actual[key][:, :, 1])
        assert not actual[key][~actual['pair_valid']].any()
    for key, flux in [('temperature', 'heat_rate'), ('concentration', 'exchange')]:
        idle = expected[flux] == 0
        np.testing.assert_array_equal(actual[key][idle], data[key][idle])
    assert np.all((actual['concentration'] >= 0) & (actual['concentration'] <= 1))
    _balance(data, actual, 1)
    return actual


def _balance(initial, result, steps):
    for key, weight in [('temperature', 'heat_capacity'), ('concentration', 'mass')]:
        factor = initial[weight].astype(float)
        if key == 'concentration':
            factor = factor[..., None]
        old, new = initial[key] * factor, result[key] * factor
        bound = 16 * np.finfo(initial['pos'].dtype).eps * steps * ((abs(old) + abs(new)).sum(axis=1) + 1)
        ratio = abs((new - old).sum(axis=1)) / bound
        assert np.all(ratio <= 1)


@pytest.mark.parametrize('axes', [(1, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 0, 0)])
def test_seams(dtype, axes):
    data = reference_case(dtype, [[-.875, .125, -1.875], [2.875, 2.875, 2.875], [2.875, .125, -1.875],
                                  [-.875, 2.875, -1.875], [2.875, 2.875, -1.875]], axes)
    reference_check(data)


def test_duplicate_images(dtype):
    data = reference_case(dtype, [[-1, 0, -2], [1, 1.5, .5], [3, 3, 3]], (1, 1, 1), 6.)
    result = reference_check(data)
    assert result['pair_valid'].all()
    np.testing.assert_array_equal(result['count'], [[2, 2, 2]])
    assert result['pair_heat_rate'][0, 1, 0] > 0
    assert result['pair_exchange'][0, 1, 0, 0] > 0


def test_translation_and_multiple_turns(dtype):
    data = reference_case(dtype, [[-.875, .125, 1], [2.875, 2.875, 1], [0, .25, 1]])
    base = reference_check(data)
    data['pos'] += np.array([[12, -9, 0], [-20, 18, 0], [8, 12, 0]], dtype)
    data['pos'] += [1.5, 2, 8]
    moved = reference_check(data)
    for key in base.keys() - {'wrapped_pos'}:
        np.testing.assert_array_equal(moved[key], base[key])


def test_shared_limits(dtype):
    data = reference_case(dtype, [[-1, 0, 0], [2.625, 0, 0], [-.625, 0, 0]], radius=.5)
    data['temperature'][:] = [10, 0, 0]
    data['concentration'][:] = [[1, 0], [0, 1], [0, 1]]
    data['mass'].fill(1)
    data['density'].fill(1)
    data['conductivity'].fill(1)
    data['dt'] = dtype(1)
    result = reference_check(data)
    np.testing.assert_array_equal(result['exchange'][0], [[-1, 1], [.5, -.5], [.5, -.5]])
    np.testing.assert_array_equal(result['heat_rate'][0], [-10, 5, 5])


@pytest.mark.parametrize('size', [0, 1, 2, 16])
def test_sparse_and_cutoff(dtype, size):
    data = reference_case(dtype, [[0, 0, 2 * idx] for idx in range(size)], radius=.125)
    if size == 16:
        data['pos'][0, 1:3, 2] = [.125, .0625]
    result = reference_check(data)
    assert result['pair_valid'].sum() == (2 if size == 16 else 0)


def test_inactive_and_insulated(dtype):
    data = reference_case(dtype, [[idx / 16, 0, 0] for idx in range(6)])
    data['valid'][0, 0] = False
    data['density'][0, 1] = 0
    data['mass'][0, 2] = -1
    data['conductivity'][0, 3:] = 0
    data['diffusivity'][1] = 0
    result = reference_check(data)
    np.testing.assert_array_equal(result['temperature'], data['temperature'])
    np.testing.assert_array_equal(result['concentration'][..., 1], data['concentration'][..., 1])
    assert result['exchange'].any()


def test_continuous_rebuild(dtype):
    data = reference_case(dtype, [[-.875, 0, 0], [2.875, 0, 0], [1, 0, 0], [0, .25, 0]])
    initial = data.copy()
    masks = set()
    for step in range(1, 10):
        result = reference_check(data)
        masks.add(tuple(result['pair_valid'][0]))
        _balance(initial, result, step)
        for key in ('temperature', 'concentration', 'cumulative_exchange'):
            data[key] = result[key]
        data['pos'] = data['pos'] + np.array([[8.25, 0, 0], [-4.25, 0, 0], [0, 3, 0], [0, 0, 0]], dtype)
    assert len(masks) >= 4


def test_batch_isolation(dtype):
    rng = np.random.default_rng(48)
    data = reference_case(dtype, np.zeros((7, 3)), nenv=129, radius=1.75)
    data['pos'][:] = rng.integers(-96, 96, data['pos'].shape) / 16
    data['pos'][..., 2] *= .125
    data['valid'][:] = rng.random((129, 7)) > .15
    data['dt'] = np.arange(129, dtype=dtype) / 256
    data['concentration'][:] = rng.random((129, 7, 2))
    result = reference_check(data)
    for key in ('temperature', 'concentration'):
        np.testing.assert_array_equal(result[key][0], data[key][0])


TOL = 16 * np.finfo(np.float32).eps
STATE = ('temperature', 'concentration', 'cumulative_exchange')


def kernel_case(kind):
    nenv = {'tail': 129, 'mixed': 7, 'inactive': 7}.get(kind, 1)
    points = [[.125, .125, .125], [3.875, 2.875, 4.875], [3.875, .125, .125], [.125, 2.875, .125]]
    pos = np.tile(np.array(points, np.float32), (nenv, 1, 1))

    def field(values):
        return np.tile(np.asarray(values, np.float32), (nenv, 1))

    data = dict(pos=pos, mass=field([1, 1.5, 2, 1]), density=field([2, 3, 4, 1]),
                temperature=field([12, 3, 4, 6]), conductivity=field([1, 2, 3, 1]), heat_capacity=field([1, 2, 1, 3]),
                concentration=np.stack((field([1, 0, .25, .75]), field([0, 1, .5, 1])), axis=-1),
                valid=np.ones((nenv, 4), bool), origin=np.zeros(3, np.float32),
                box_size=np.array([4, 3, 5], np.float32),
                periodic=np.ones(3, bool), smoothing_length=np.float32(1), diffusivity=np.array([.25, .5], np.float32),
                dt=np.float32(1 / 128))
    if kind == 'mixed':
        data['periodic'][1] = False
        pos[:, 2] += [-20, 0, 10]
        pos[:, 0] += [12, 0, -15]
        data['valid'][::2, 3] = False
        data['dt'] = np.arange(nenv, dtype=np.float32) / 64
    elif kind == 'duplicates':
        pos[:] = [[0, 0, 0], [4, 3, 5], [2, 1.5, 2.5], [-8, 6, -10]]
        data['smoothing_length'] = np.float32(7)
    elif kind == 'limited':
        pos.fill(0)
        for name in ('mass', 'density', 'conductivity', 'heat_capacity'):
            data[name].fill(1)
        data.update(dt=np.float32(1), diffusivity=1., temperature=field([12, 0, 0, 0]))
        data['concentration'][0] = [[1, 0], [0, 1], [0, 1], [0, 1]]
    elif kind == 'inactive':
        data['density'][0, 0] = 0
        data['mass'][1, 0] = -1
        pos[2, 2, 1] = np.nan
        data['temperature'][3, 1] = np.inf
        data['conductivity'][4] = 0
        data['valid'][5] = False
        data['heat_capacity'][6, 3] = 0
        data['diffusivity'][0] = 0
    elif kind == 'tail':
        rng = np.random.default_rng(148)
        pos[:] = rng.integers(-96, 96, pos.shape) / 16
        data['valid'][:] = rng.random((nenv, 4)) > .1
        data['concentration'][:] = rng.random((nenv, 4, 2))
        data['dt'] = np.arange(nenv, dtype=np.float32) / 256
        data['smoothing_length'] = np.float32(1.75)
        pos[0, :2] = [[0, 0, 0], [1.75, 0, 0]]
        data['valid'][0, :2] = True
        pos[-1, :2] = [[0, 0, 0], [3.75, 0, 0]]
        data['valid'][-1, :2] = True
    elif kind == 'empty':
        data['periodic'][:] = False
    elif kind == 'single_channel':
        data['concentration'] = data['concentration'][:, :, :1]
        data['diffusivity'] = .25
        data['cumulative_exchange'] = field([1, -2, 3, -4])[..., None]
    elif kind == 'insulated':
        data['conductivity'].fill(0)
        data['diffusivity'][1] = 0
    elif kind == 'decimal_box':
        data['origin'][:] = [-.1, .05, .01]
        data['box_size'][:] = [3.9, 2.8, 4.8]
        pos[0, 1] += [-7.8, 5.6, -9.6]
    elif kind == 'two_particles':
        for name in ('pos', 'mass', 'density', 'temperature', 'conductivity', 'heat_capacity',
                     'valid', 'concentration'):
            data[name] = data[name][:, :2]
        data['dt'] = 0.
    return data


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    if request.param == 'nki':
        return lambda leaf, args: leaf.simulate_batch(*args)
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled_support.fresh()

    def compiled(leaf, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        size = Path(neff).stat().st_size
        counts = compiler.instruction_counts(folder)
        assert size > 0 and counts['COPY_PREDICATED'] > 0
        return outputs

    return compiled


def kernel_check(actual, expected, data):
    assert actual.keys() == expected.keys()
    squared = (expected['displacement'] ** 2).sum(axis=-1)
    cutoff = data['smoothing_length'] ** 2
    near = np.count_nonzero(abs(squared - cutoff) < TOL * (cutoff + 1))
    assert near * 100 <= squared.size
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype
        if target.dtype.kind != 'f':
            np.testing.assert_array_equal(value, target, err_msg=name)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        scale = abs(target.astype(float))
        if name in ('heat_rate', 'exchange'):
            scale.fill(0.)
            for slot, ids in enumerate(expected['pair'][0]):
                scale[:, ids] += abs(expected['pair_' + name][:, slot].astype(float))
        if name == 'cumulative_exchange':
            scale = abs(expected['exchange'].astype(float)) + abs(data.get(name, 0))
        ratio = abs(value[finite].astype(float) - target[finite]) / (TOL * (scale[finite] + 1))
        assert np.all(ratio <= 1), name
    for name in ('pair_exchange', 'pair_heat_rate'):
        np.testing.assert_array_equal(actual[name][:, :, 0], -actual[name][:, :, 1])
        np.testing.assert_array_equal(actual[name][~expected['pair_valid']], 0)
    for name, net in zip(STATE, ('heat_rate', 'exchange', 'exchange'), strict=True):
        idle = expected[net] == 0
        if name == 'temperature':
            idle |= np.broadcast_to(data['dt'], (len(idle),))[:, None] == 0
        np.testing.assert_array_equal(actual[name][idle].view(np.uint32), expected[name][idle].view(np.uint32))
    assert ((actual['concentration'] >= 0) & (actual['concentration'] <= 1)).all()


def _run(leaf, data, launch):
    from neuron_sim.sph.boundary.sph_periodic_transport import kernel as transport

    expected = reference(**data)
    chunks = {name: [] for name in expected}
    for args in leaf.batches(transport.pack(**data)):
        for name, output in zip(leaf.writes, launch(leaf, args), strict=True):
            target = expected[name]
            if name == 'pair_valid':
                assert output.dtype == np.int32 and np.isin(output, [0, 1]).all()
                output = output.astype(bool)
            chunks[name].append(output.reshape(128 * leaf.G, *target.shape[1:]))
    actual = {name: np.concatenate(parts)[:len(data['pos'])] for name, parts in chunks.items()}
    kernel_check(actual, expected, data)
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('kind', ['corner', 'mixed', 'duplicates', 'limited', 'inactive', 'empty', 'tail', 'steps',
                                  'single_channel', 'insulated', 'decimal_box', 'two_particles'])
def test_transport(launch, kind):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.boundary.sph_periodic_transport import kernel as transport

    data = kernel_case(kind)
    leaf = transport.build(*data['concentration'].shape[1:], G=2 if kind == 'insulated' else 1)
    assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
    result = _run(leaf, data, launch)
    if kind == 'duplicates':
        np.testing.assert_array_equal(result['count'], 3)
        assert result['pair_heat_rate'][0, 0, 0] != 0 and result['pair_exchange'][0, 0, 0, 0] != 0
    elif kind == 'limited':
        np.testing.assert_allclose(result['heat_rate'], [[-12, 4, 4, 4]], atol=TOL, rtol=TOL)
        np.testing.assert_allclose(result['exchange'][0, 0], [-1, 1], atol=TOL, rtol=TOL)
    elif kind == 'empty':
        assert not result['pair_valid'].any()
    elif kind == 'steps':
        masks = {result['pair_valid'].tobytes()}
        for step in range(1, 4):
            data.update({name: result[name] for name in STATE})
            data['pos'][0, 0] += [4.75, 0, -5]
            data['periodic'][1] = step != 1
            data['box_size'][0] = 4 + step / 8
            data['origin'][2] = -step / 4
            data['smoothing_length'] = np.float32(1 + step / 8)
            data['diffusivity'] *= .75
            data['dt'] = np.float32(step / 64)
            result = _run(leaf, data, launch)
            masks.add(result['pair_valid'].tobytes())
        assert len(masks) >= 3


@pytest.mark.simulator
def test_nki_public_batch():
    from neuron_sim.sph.boundary.sph_periodic_transport import kernel as transport

    data = kernel_case('tail')
    kernel_check(transport.sph_periodic_transport(**data, G=2), reference(**data), data)
