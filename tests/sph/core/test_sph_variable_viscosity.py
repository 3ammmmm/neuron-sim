"""Validate both physical execution paths against the float32 NumPy reference.

Particle-wise and pair-wise checks for bounded SPH rheology.
"""

import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from neuron_sim.sph.core.sph_variable_viscosity.reference import sph_variable_viscosity
from neuron_sim.sph.core.sph_viscosity.reference import sph_viscosity
from tests.support import compiled as compiled_support

CASES = [('shear', 1), ('mixed', 7), ('constant', 7), ('clamp', 1), ('uniform', 1), ('coincident', 7),
         ('support', 1), ('disabled', 7), ('empty', 1), ('invalid', 7), ('nonfinite', 7), ('repeated', 1),
         ('reversed', 7), ('zero_dt', 7), ('frames', 7), ('tail', 129), ('neighbors', 7)]


def _scene(case, nenv):
    rng = np.random.default_rng(121 + nenv)
    shape = (nenv, 7 if case == 'neighbors' else 4)
    pos = rng.uniform(-0.35, 0.35, (*shape, 3)).astype(np.float32)
    vel = rng.uniform(-1, 1, pos.shape).astype(np.float32)
    pair = np.tile(np.array([[0, 1], [1, 2], [2, 0], [3, 1]], np.int32), (nenv, 1, 1))
    flags = np.ones(shape, bool)
    data = dict(pos=pos, vel=vel, mass=rng.uniform(0.5, 1.5, shape).astype(np.float32),
                density=rng.uniform(3, 6, shape).astype(np.float32), smoothing_length=1.25,
                viscosity=0.55, shear_slope=np.tile(np.array([0.1, -0.1, 0.2, -0.2], np.float32), (nenv, 1)),
                viscosity_min=0.05, viscosity_max=1.2, dt=np.linspace(0.01, 0.15, nenv, dtype=np.float32),
                valid=np.ones(shape, bool), pair=pair, pair_valid=flags)
    if case == 'neighbors':
        neighbors = sph_cell_neighbors(pos, data['valid'], np.zeros(3), 0.75, 1.25, 21)
        data.update(pair=neighbors.pair, pair_valid=neighbors.pair_valid,
                    shear_slope=rng.uniform(-0.2, 0.2, shape).astype(np.float32))
    elif case == 'shear':
        vel.fill(0)
        vel[:, :, 0] = 3 * pos[:, :, 1]
    elif case == 'mixed':
        data['viscosity'] = rng.uniform(0.2, 0.8, shape).astype(np.float32)
    elif case == 'constant':
        data['shear_slope'] = 0
    elif case == 'clamp':
        data['shear_slope'] *= 1000
    elif case == 'uniform':
        vel[:] = [1, 0, -2]
    elif case == 'coincident':
        pos[:, 0] = pos[:, 1]
    elif case == 'support':
        pos[:] = [[0, 0, 0], [1, 0, 0], [0.5, 0, 0], [3, 0, 0]]
        data['smoothing_length'] = 1.
    elif case == 'disabled':
        flags.fill(False)
        pair.fill(-99)
        vel.fill(-0.)
    elif case == 'empty':
        data.update(pair=pair[:, :0], pair_valid=flags[:, :0])
    elif case == 'invalid':
        data['valid'][0, 0] = False
        data['mass'][1, 1] = 0
        data['density'][2, 2] = -1
        data['shear_slope'][0, 0] = np.nan
    elif case == 'nonfinite':
        data['mass'][0, 0] = np.nan
        data['density'][1, 1] = np.inf
        pos[2, 2, 1] = np.nan
        vel[3, 3, 2] = -np.inf
    elif case == 'repeated':
        pair[:, 1:3] = [[0, 1], [1, 0]]
    elif case == 'reversed':
        data['pair'] = pair[..., ::-1]
    elif case == 'zero_dt':
        data['dt'] = 0
    elif case == 'tail':
        flags[:] = rng.random(shape) > 0.2
        data['valid'][:] = rng.random(shape) > 0.1
        pair[~flags] = [-1, 999]
        pair[-1] = [[3, 0], [0, 2], [2, 3], [1, 0]]
        flags[-1] = True
        data['valid'][-1] = True
    return data


def _masks(data):
    active = data['valid'].copy()
    for name in ('mass', 'density'):
        active &= np.isfinite(data[name]) & (data[name] > 0)
    for name in ('pos', 'vel'):
        active &= np.isfinite(data[name]).all(-1)
    flags = data['pair_valid'].copy()
    env, slot = np.nonzero(flags)
    left, right = data['pair'][env, slot].T
    distance = np.linalg.norm(data['pos'][env, left] - data['pos'][env, right], axis=1)
    flags[env, slot] = active[env, left] & active[env, right] & (distance < data['smoothing_length'])
    return active, flags


def _check(data, actual):
    expected = sph_variable_viscosity(**data)
    active, flags = _masks(data)
    if 'active' in actual:
        assert actual['active'].dtype == actual['pair_active'].dtype == np.int32
        np.testing.assert_array_equal(actual['active'], active)
        np.testing.assert_array_equal(actual['pair_active'], flags)
    for name, reference in expected.items():
        value = actual[name]
        assert value.dtype == np.float32 and value.shape == reference.shape
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(value[~finite], reference[~finite])
        scale = np.abs(reference.astype(np.float64)) + 1
        if name == 'force':
            scale.fill(1)
            env, slot = np.nonzero(flags)
            for end in range(2):
                np.add.at(scale, (env, data['pair'][env, slot, end]), np.abs(expected['pair_force'][env, slot, end]))
        ratio = np.zeros(value.shape, np.float64)
        ratio[finite] = np.abs(value[finite].astype(np.float64) - reference[finite]) / scale[finite]
        ratio /= 16 * np.finfo(np.float32).eps
        worst = np.unravel_index(ratio.argmax(), ratio.shape) if ratio.size else ()
        assert ratio.max(initial=0) <= 1, (name, worst)
        if name != 'vel':
            np.testing.assert_array_equal(value[reference == 0], 0)
    untouched = (~active | (np.asarray(data['dt']).reshape(-1, 1) == 0)
                 | ~np.any(expected['force'] != 0, axis=2))
    np.testing.assert_array_equal(actual['vel'][untouched].view(np.uint32), data['vel'][untouched].view(np.uint32))
    np.testing.assert_array_equal(actual['pair_force'][:, :, 0], -actual['pair_force'][:, :, 1])


@pytest.fixture(params=['nki', pytest.param('compiler', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    if request.param == 'nki':
        return lambda leaf, args: leaf.simulate_batch(*args)
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled_support.fresh()

    def compiled(leaf, args):
        directory = tmp_path / str(len(list(tmp_path.iterdir())))
        directory.mkdir()
        neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(directory),
                                              simulate_compiled=True)
        size = Path(neff).stat().st_size
        stats = compiler.instruction_counts(directory)
        assert size > 0 and stats['COPY_PREDICATED'] > 0
        return outputs

    return compiled


def _execute(leaf, data, launch):
    from neuron_sim.sph.core.sph_variable_viscosity import kernel

    packed, count, slots = kernel._pack(**data)
    chunks = {name: [] for name in leaf.output_names}
    for args in leaf.batches(packed):
        for name, value in zip(chunks, launch(leaf, args), strict=True):
            width = slots if name in ('pair_force', 'pair_active') else count
            tail = {'gradient': (3, 3), 'strain_rate': (3, 3), 'pair_force': (2, 3), 'force': (3,), 'vel': (3,)}
            chunks[name].append(value.reshape(128 * leaf.G, -1, *tail.get(name, ()))[:, :width])
    return {name: np.concatenate(parts)[:packed.nenv] for name, parts in chunks.items()}


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', CASES)
def test_viscosity(case, nenv, launch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.core.sph_variable_viscosity import kernel

    data = _scene(case, nenv)
    leaf = kernel.build(nparticle=data['mass'].shape[1], nslot=max(1, data['pair'].shape[1]),
                        G=2 if case == 'neighbors' else 1)
    assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
    before = _execute(leaf, data, launch)
    _check(data, before)
    if case == 'clamp':
        np.testing.assert_array_equal(before['viscosity'], np.array([[1.2, 0.05, 1.2, 0.05]], np.float32))
    if case == 'frames':
        data['pair'][-1] = [[2, 3], [0, 1], [3, 0], [-1, 99]]
        data['pair_valid'][-1, 3] = False
        data['vel'][-1, 2] *= -2
        data['shear_slope'][-1] *= -1
        after = _execute(leaf, data, launch)
        _check(data, after)
        for name in before:
            np.testing.assert_array_equal(before[name][:-1], after[name][:-1])
        for name in ('gradient', 'viscosity', 'force', 'vel'):
            assert not np.array_equal(before[name][-1], after[name][-1])


@pytest.mark.simulator
def test_nki_detect_stale_material(monkeypatch):
    from neuron_sim.sph.core.sph_variable_viscosity import kernel

    gather = kernel._gather

    def stale(context, pair, particles, ordinal):
        if particles.shape[1] == 1:
            particles = context.fields['viscosity']
        return gather(context, pair, particles, ordinal)

    monkeypatch.setattr(kernel, '_gather', stale)
    data = _scene('shear', 1)
    with pytest.raises(AssertionError, match='pair_force'):
        _check(data, kernel.run(**data))


@pytest.mark.simulator
@pytest.mark.parametrize('count', [0, 1, 4])
def test_nki_empty_arrays(count):
    from neuron_sim.sph.core.sph_variable_viscosity import kernel

    data = _scene('empty', 1)
    for name in ('pos', 'vel', 'mass', 'density', 'shear_slope', 'valid'):
        data[name] = data[name][:, :count]
    _check(data, kernel.run(**data, G=2))


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, points, environments=1):
    pos = np.tile(np.asarray(points, dtype).reshape(-1, 3), (environments, 1, 1))
    shape = pos.shape[:2]
    edges = list(itertools.combinations(range(len(points)), 2))
    pair = np.tile(np.asarray(edges, int).reshape(-1, 2), (environments, 1, 1))
    return dict(pos=pos, vel=np.zeros_like(pos), mass=np.ones(shape, dtype), density=np.full(shape, 4, dtype),
                smoothing_length=1, viscosity=0.5, shear_slope=-0.125, viscosity_min=0.0625, viscosity_max=2,
                dt=0.125, valid=np.ones(shape, bool), pair=pair, pair_valid=np.ones(pair.shape[:2], bool))


def reference(data):
    """Scan each particle's incident slots, then evaluate both directed forces separately."""
    pos, vel, mass, density = (data[key].astype(float) for key in ('pos', 'vel', 'mass', 'density'))
    radius = float(data['smoothing_length'])
    gradient = np.zeros((*pos.shape, 3))
    strain = np.zeros_like(gradient)
    shear = np.zeros_like(mass)
    mu = np.zeros_like(mass)
    pair_force = np.zeros((*data['pair'].shape, 3))
    force = np.zeros_like(pos)
    gradient_sum = np.zeros_like(gradient)
    force_sum = np.zeros_like(force)
    fields = [np.broadcast_to(data[key], mass.shape).astype(float)
              for key in ('viscosity', 'shear_slope', 'viscosity_min', 'viscosity_max')]
    for env, frame in enumerate(pos):
        volume = {}
        for index, point in enumerate(frame):
            weight, rho = mass[env, index], density[env, index]
            if (data['valid'][env, index] and 0 < weight < math.inf and 0 < rho < math.inf
                    and np.isfinite(point).all() and np.isfinite(vel[env, index]).all()):
                volume[index] = weight / rho
        for center in volume:
            key = env, center
            for slot, ends in enumerate(data['pair'][env]):
                if not data['pair_valid'][env, slot] or center not in ends:
                    continue
                other = ends[1] if ends[0] == center else ends[0]
                if other not in volume:
                    continue
                offset = frame[other] - frame[center]
                fraction = sum(value * value for value in offset) / radius**2
                radial = max(0., 1 - fraction)
                coeff = (1890 / (64 * math.pi)) / radius**5 * radial * radial
                for row, speed in enumerate(vel[env, other] - vel[key]):
                    for col, delta in enumerate(offset):
                        term = volume[other] * (speed * (coeff * delta))
                        gradient[key][row, col] += term
                        gradient_sum[key][row, col] += abs(term)
            total = 0.
            for row in range(3):
                for col in range(3):
                    strain[key][row, col] = (gradient[key][row, col] + gradient[key][col, row]) / 2
                total += sum(value * value for value in strain[key][row])
            shear[key] = math.sqrt(2 * total)
            base, slope, lower, upper = (field[key] for field in fields)
            mu[key] = min(upper, max(lower, base + slope * shear[key]))
        for slot, ends in enumerate(data['pair'][env]):
            if not data['pair_valid'][env, slot] or any(index not in volume for index in ends):
                continue
            for side, center in enumerate(ends):
                other = ends[1 - side]
                distance = math.sqrt(sum(value * value for value in frame[center] - frame[other]))
                kernel = (45 / math.pi) / radius**6 * max(0., radius - distance)
                average = mu[env, center] / 2 + mu[env, other] / 2
                factor = average * (volume[center] * volume[other]) * kernel
                for axis in range(3):
                    term = factor * (vel[env, other, axis] - vel[env, center, axis])
                    pair_force[env, slot, side, axis] = term
                    force[env, center, axis] += term
                    force_sum[env, center, axis] += abs(term)
        step = float(np.broadcast_to(data['dt'], (len(pos),))[env])
        for center in volume:
            vel[env, center] += step * (force[env, center] / mass[env, center])
    expected = dict(gradient=gradient, strain_rate=strain, shear_rate=shear, viscosity=mu,
                    pair_force=pair_force, force=force, vel=vel)
    return expected, dict(gradient=gradient_sum, force=force_sum)


def check(data):
    expected, sums = reference(data)
    with np.errstate(all='raise'):
        actual = sph_variable_viscosity(**data)
    assert actual.keys() == expected.keys()
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == data['pos'].dtype
        if value.dtype == np.float64:
            np.testing.assert_array_equal(value, target, err_msg=name)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        bound = 16 * np.finfo(np.float32).eps * (1 + sums.get(name, abs(target)))
        ratio = abs(value[finite].astype(float) - target[finite]) / bound[finite]
        assert np.all(ratio <= 1), name
    np.testing.assert_array_equal(actual['pair_force'][:, :, 0], -actual['pair_force'][:, :, 1])
    fixed = np.all(expected['force'] == 0, axis=-1) | (np.asarray(data['dt']).reshape(-1, 1) == 0)
    np.testing.assert_array_equal(actual['vel'][fixed].view(np.uint8), data['vel'][fixed].view(np.uint8))
    return actual


@pytest.mark.parametrize('speed', [0, 3])
def test_translation(dtype, speed):
    data = scene(dtype, [[0, 0, 0], [0.5, 0, 0], [0, 0.25, 0]])
    data['vel'][:] = [speed, -speed, speed]
    result = check(data)
    for name in ('gradient', 'strain_rate', 'shear_rate', 'force'):
        np.testing.assert_array_equal(result[name], 0)
    np.testing.assert_array_equal(result['viscosity'], 0.5)


@pytest.mark.parametrize('rotation', [True, False])
def test_cube_rotation_or_simple_shear(dtype, rotation):
    data = scene(dtype, list(itertools.product([0, 0.75], repeat=3)))
    data['vel'][..., 0] = 2 * data['pos'][..., 1]
    if rotation:
        data['vel'][..., 1] = -2 * data['pos'][..., 0]
    result = check(data)
    gradient = result['gradient']
    assert np.all(gradient[..., 0, 1] > 0)
    if rotation:
        np.testing.assert_array_equal(gradient, -gradient.swapaxes(-1, -2))
        np.testing.assert_array_equal(result['shear_rate'], 0)
        np.testing.assert_array_equal(result['viscosity'], 0.5)
    else:
        np.testing.assert_array_equal(gradient[..., 1, 0], 0)
        np.testing.assert_array_equal(result['shear_rate'], gradient[..., 0, 1])
        assert np.all(result['viscosity'] < 0.5)


def test_mixed_material_reversal(dtype):
    data = scene(dtype, [[0, 0, 0], [0.5, 0, 0]])
    data['mass'][0, 1] = 2
    data['vel'][0, 1] = [1, -2, 3]
    data.update(viscosity_min=np.array([[0.25, 0]]), viscosity_max=np.array([[2, 1.5]]),
                shear_slope=np.array([[-4, 4]]))
    result = check(data)
    np.testing.assert_array_equal(result['viscosity'], [[0.25, 1.5]])
    assert result['force'][0, 0, 0] > 0
    data['pair'] = data['pair'][..., ::-1]
    reverse = check(data)
    for name in ('gradient', 'viscosity', 'force', 'vel'):
        np.testing.assert_array_equal(reverse[name], result[name])


@pytest.mark.parametrize('constant', [0, 0.75])
def test_constant_limit(dtype, constant):
    data = scene(dtype, [[0, 0, 0], [0, 0, 0], [0, 0.25, 0], [1, 0, 0], [2, 0, 0]])
    data['vel'][0, :, 0] = np.arange(5)
    data.update(viscosity=constant, shear_slope=0, viscosity_min=0)
    result = check(data)
    args = {key: data[key] for key in ('pos', 'vel', 'mass', 'density', 'smoothing_length', 'viscosity',
                                      'valid', 'pair', 'pair_valid')}
    _, pairs, net = sph_viscosity(**args)
    np.testing.assert_array_equal(result['pair_force'], pairs)
    np.testing.assert_array_equal(result['force'], net)
    np.testing.assert_array_equal(result['pair_force'][0, 2:4], 0)


@pytest.mark.parametrize('count', [0, 1, 3])
def test_empty_neighborhood(dtype, count):
    data = scene(dtype, [[0, 0, 0]] * count)
    data['pair_valid'].fill(False)
    data['pair'].fill(-99)
    data['vel'].fill(-0.)
    result = check(data)
    np.testing.assert_array_equal(result['viscosity'], 0.5)


def test_invalid_and_repeated(dtype):
    data = scene(dtype, [[index / 16, 0, 0] for index in range(9)])
    data['vel'][0, :, 1] = np.arange(9)
    data['pair'][0, -1] = [1, 0]
    data['mass'][0, 2:4] = [0, np.nan]
    data['density'][0, 4:6] = [-1, np.inf]
    data['valid'][0, 6] = False
    data['pos'][0, 7, 0] = np.nan
    data['vel'][0, 8, 2] = np.inf
    data['viscosity'] = np.full((1, 9), np.nan)
    data['viscosity'][0, :2] = [0.25, 1]
    result = check(data)
    np.testing.assert_array_equal(result['viscosity'][0, 2:], 0)
    np.testing.assert_array_equal(result['force'][0, 0], 2 * result['pair_force'][0, 0, 0])


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_neighbor_batch(dtype, environments):
    rng = np.random.default_rng(2109)
    data = scene(dtype, [[0, 0, 0]] * 7, environments)
    shape = data['mass'].shape
    data['pos'][:] = rng.uniform(-0.5, 0.5, data['pos'].shape)
    data['vel'][:] = rng.uniform(-1, 1, data['vel'].shape)
    data['mass'][:] = rng.uniform(0.5, 1.5, shape)
    data['density'][:] = rng.uniform(3, 6, shape)
    data['valid'][:] = rng.random(shape) > 0.1
    data.update(smoothing_length=1.25, dt=np.linspace(0, 0.25, environments, dtype=dtype),
                viscosity=rng.uniform(0.25, 1, shape).astype(dtype),
                shear_slope=rng.uniform(-0.2, 0.2, shape).astype(dtype))
    neighbors = sph_cell_neighbors(data['pos'], data['valid'], np.zeros(3), 0.75, 1.25, 21)
    data.update(pair=neighbors.pair, pair_valid=neighbors.pair_valid)
    check(data)


@pytest.mark.parametrize(('field', 'value'), [('smoothing_length', 0), ('dt', -1), ('viscosity', -1),
                                             ('shear_slope', np.nan), ('viscosity_min', 3), ('viscosity_max', np.inf),
                                             ('pair', [[[1, 1]]]), ('pair', [[[-1, 0]]]), ('pair', [[[0, 2]]])])
def test_invalid_input(dtype, field, value):
    data = scene(dtype, [[0, 0, 0], [0.25, 0, 0]])
    data[field] = value
    with pytest.raises(ValueError):
        sph_variable_viscosity(**data)
