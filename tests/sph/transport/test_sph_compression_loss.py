"""Closed-form and scalar checks of SPH compression and energy recovery.

The kernel cases check both physical execution paths against the independent float32 SPH reference.
"""

import math
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from neuron_sim.sph.transport.sph_compression_loss.reference import sph_compression_loss
from neuron_sim.sph.transport.sph_compression_loss.reference import sph_compression_loss as reference
from neuron_sim.types import Model, Option, make_data_class
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def case(request):
    dtype = request.param
    return dict(pos=np.array([[[0, 0, 0], [0.5, 0, 0]]], dtype),
                vel=np.array([[[0.52, 3, -2], [0, 1, 4]]], dtype), mass=np.array([[1, 2]], dtype),
                density=np.array([[2, 4]], dtype), sound_speed=np.array([[3, 5]], dtype),
                smoothing_length=1., valid=np.ones((1, 2), bool), pair=np.array([[[0, 1]]]),
                pair_valid=np.ones((1, 1), bool))


def compare(result, expected, dtype, scales=None):
    ratios = {}
    for name, target in expected.items():
        actual = result[name]
        assert actual.shape == target.shape and actual.dtype == dtype
        if dtype == np.float64:
            np.testing.assert_array_equal(actual, target, err_msg=name)
        else:
            scale = (scales or {}).get(name, abs(target))
            error = abs(actual.astype(float) - target)
            ratios[name] = float(np.max(error / (16 * np.finfo(np.float32).eps * (scale + 1)), initial=0))
            assert ratios[name] <= 1, ratios
            np.testing.assert_array_equal(actual[scale == 0], 0)


def test_two_particles(case):
    result = sph_compression_loss(**case)
    magnitude = 2 * (945 / (32 * math.pi) * (9 / 16))
    force = np.array([[[-magnitude, 0, 0], [magnitude, 0, 0]]])
    power = 0.52 * magnitude
    expected = dict(approach_speed=np.array([[0.52]]), viscosity=np.array([[2.]]),
                    pair_force=force[:, None], force=force, acceleration=force / case['mass'][..., None],
                    pair_power=np.array([[power]]), internal_energy_rate=np.array([[power / 2, power / 4]]))
    compare(result, expected, case['pos'].dtype)
    momentum_rate = case['mass'][..., None] * result['acceleration']
    np.testing.assert_array_equal(momentum_rate.sum(axis=1), 0)
    work = (case['vel'] * momentum_rate).sum(axis=(1, 2))
    heat = (case['mass'] * result['internal_energy_rate']).sum(axis=1)
    np.testing.assert_array_equal(heat, -work)
    assert heat[0] > 0


def test_shared_node_balance(case):
    dtype = case['pos'].dtype
    case.update(pos=np.array([[[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0]]], dtype),
                vel=np.array([[[0.52, 0.52, 1], [0, 0, 2], [0, 0, 3]]], dtype),
                mass=np.array([[1, 2, 2]], dtype), density=np.array([[2, 4, 4]], dtype), sound_speed=4.,
                valid=np.ones((1, 3), bool), pair=np.array([[[0, 1], [2, 0]]]), pair_valid=np.ones((1, 2), bool))
    result = sph_compression_loss(**case)
    expected, scales = scalar(**case)
    compare(result, expected, dtype, scales)
    momentum_rate = case['mass'][..., None] * result['acceleration']
    np.testing.assert_array_equal(momentum_rate.sum(axis=1), 0)
    work = (momentum_rate * case['vel']).sum(axis=(1, 2))
    heat = (case['mass'] * result['internal_energy_rate']).sum(axis=1)
    np.testing.assert_array_equal(-work, result['pair_power'].sum(axis=1))
    np.testing.assert_array_equal(heat, -work)


@pytest.mark.parametrize(('distance', 'velocity'), [(0.5, -1), (0.5, 0), (0, 1), (1, 1), (1.5, 1)])
def test_no_response(case, distance, velocity):
    case['pos'][0, 1, 0] = distance
    case['vel'][0, 0, 0] = velocity
    with np.errstate(all='raise'):
        for value in sph_compression_loss(**case).values():
            np.testing.assert_array_equal(value, 0)


def scalar(pos, vel, mass, density, smoothing_length, sound_speed, valid, pair, pair_valid, alpha=1., beta=2.):
    radius = float(smoothing_length)
    sound = np.broadcast_to(sound_speed, mass.shape)
    speed = np.zeros(pair_valid.shape)
    viscosity = np.zeros_like(speed)
    power = np.zeros_like(speed)
    forces = np.zeros((*pair.shape, 3))
    total = np.zeros(pos.shape)
    absolute = np.zeros_like(total)
    heat = np.zeros(mass.shape)
    for env, records in enumerate(pair):
        for slot, (first, second) in enumerate(records):
            if not pair_valid[env, slot] or not (valid[env, first] and valid[env, second]):
                continue
            offset = pos[env, second].astype(float) - pos[env, first]
            relative = vel[env, second].astype(float) - vel[env, first]
            squared = sum(component * component for component in offset)
            product = sum(offset[axis] * relative[axis] for axis in range(3))
            if squared >= radius**2 or product >= 0:
                continue
            speed[env, slot] = -product / math.sqrt(squared)
            mu = radius * product / (squared + radius**2 / 100)
            acoustic = (float(sound[env, first]) + float(sound[env, second])) / 2
            rho = (float(density[env, first]) + float(density[env, second])) / 2
            stress = mu * (beta * mu - alpha * acoustic) / rho
            viscosity[env, slot] = stress
            derivative = -6 * (315 / (64 * math.pi)) / radius**5 * (1 - squared / radius**2)**2
            coefficient = float(mass[env, first]) * float(mass[env, second]) * stress * derivative
            power[env, slot] = coefficient * product
            for side, (target, source) in enumerate(((first, second), (second, first))):
                heat[env, target] += power[env, slot] / 2
                for axis in range(3):
                    term = coefficient * (float(pos[env, source, axis]) - float(pos[env, target, axis]))
                    forces[env, slot, side, axis] = term
                    total[env, target, axis] += term
                    absolute[env, target, axis] += abs(term)
    expected = dict(approach_speed=speed, viscosity=viscosity, pair_power=power, pair_force=forces,
                    force=total, acceleration=total / mass[..., None], internal_energy_rate=heat / mass)
    return expected, dict(force=absolute, acceleration=absolute / mass[..., None])


@pytest.mark.parametrize('environments', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_neighbors(dtype, environments):
    rng = np.random.default_rng(2600 + environments)
    shape = (environments, 9)
    pos = rng.integers(-7, 8, (*shape, 3)).astype(dtype) / 8
    valid = rng.random(shape) > 0.1
    grid = sph_cell_neighbors(pos, valid, [0, 0, 0], 0.5, 1.25, 36)
    data = dict(pos=pos, vel=rng.integers(-12, 13, pos.shape).astype(dtype) / 8,
                mass=rng.uniform(0.5, 3, shape).astype(dtype), density=rng.uniform(1, 5, shape).astype(dtype),
                sound_speed=rng.uniform(1, 7, shape).astype(dtype), smoothing_length=1.25, alpha=0.75, beta=1.5,
                valid=valid, pair=grid.pair, pair_valid=grid.pair_valid)
    expected, scales = scalar(**data)
    result = sph_compression_loss(**data)
    compare(result, expected, dtype, scales)
    forces = result['pair_force']
    np.testing.assert_array_equal(forces[:, :, 0], -forces[:, :, 1])
    assert np.any(result['pair_power'] > 0) and np.all(result['pair_power'] >= 0)
    assert np.all(result['internal_energy_rate'] >= 0)


@pytest.mark.parametrize(('alpha', 'beta'), [(0., 0.), (1., 0.), (0., 2.)])
def test_reversed_repeated_pair(case, alpha, beta):
    case.update(pair=np.array([[[1, 0], [0, 1], [-4, 88]]]), pair_valid=np.array([[True, True, False]]),
                sound_speed=4., alpha=alpha, beta=beta)
    expected, scales = scalar(**case)
    compare(sph_compression_loss(**case), expected, case['pos'].dtype, scales)


@pytest.mark.parametrize(('field', 'bad'), [('mass', 0), ('density', -1), ('sound_speed', np.inf),
                                           ('vel', np.nan), ('pos', np.inf), ('valid', False)])
def test_bad_neighbor(case, field, bad):
    baseline = sph_compression_loss(**case)
    for name in ('mass', 'density', 'sound_speed', 'vel', 'pos', 'valid'):
        case[name] = case[name][:, [0, 1, 1]]
    case[field][0, 2] = bad
    case.update(pair=np.array([[[0, 1], [0, 2]]]), pair_valid=np.ones((1, 2), bool))
    with np.errstate(all='raise'):
        result = sph_compression_loss(**case)
    for name, original in baseline.items():
        np.testing.assert_array_equal(result[name][:, :-1], original)
        np.testing.assert_array_equal(result[name][:, -1], 0)


def test_empty(case):
    case.update(pair=case['pair'][:, :0], pair_valid=case['pair_valid'][:, :0])
    for value in sph_compression_loss(**case).values():
        np.testing.assert_array_equal(value, 0)


@pytest.mark.parametrize(('field', 'bad'), [('alpha', -1), ('beta', np.nan), ('smoothing_length', 0),
                                           ('pair', [[[1, 1]]]), ('pair', [[[0, 2]]]), ('pair', [[[-1, 0]]])])
def test_invalid_input(case, field, bad):
    case[field] = bad
    with pytest.raises(ValueError):
        sph_compression_loss(**case)


CASES = ('reverse', 'coincident', 'support', 'unequal', 'shared', 'repeated', 'disabled', 'invalid',
         'linear', 'quadratic', 'zero_stress', 'replace129')


def _scene(case, nenv):
    pos = np.tile(np.array([[0, 0, 0], [.4, .1, -.2], [-.2, .3, .1], [.3, -.4, .2], [.6, 0, 0]], np.float32),
                  (nenv, 1, 1))
    vel = -pos * np.linspace(.3, 1.7, nenv, dtype=np.float32)[:, None, None]
    mass = np.tile(np.array([.25, 3, .7, 1.5, 4], np.float32), (nenv, 1))
    pair = np.tile(np.array([[0, 1], [2, 0], [0, 3], [4, 1]], np.int32), (nenv, 1, 1))
    enabled = np.ones(pair.shape[:2], bool)
    valid = np.ones_like(mass, bool)
    density = mass + 1.25
    sound = mass + 2.
    if case == 'coincident':
        pos[:, 1] = pos[:, 0]
    elif case == 'support':
        pos[:, 1] = [1, 0, 0]
        pos[:, 2] = [-1.1, 0, 0]
        vel[:, 3] = [0, 0, 0]
    elif case == 'unequal':
        enabled[:, 1:] = False
    elif case == 'repeated':
        pair[:, 1:3] = [[1, 0], [0, 1]]
    elif case == 'disabled':
        enabled[:] = False
        pair[:] = [-999, 123456]
    elif case == 'invalid':
        pos[0, 1, 2] = np.nan
        vel[1, 0, 0] = np.inf
        mass[2, 1] = 0
        density[3, 2] = -1
        sound[4, 3] = np.inf
        valid[5, 0] = False
        mass[6, 0] = np.nan
    elif case == 'replace129':
        enabled[::3, 2] = False
        pair[1::2, 0] = [3, 2]
    return dict(pos=pos, vel=vel, mass=mass, density=density, smoothing_length=1. if case == 'support' else 1.2,
                sound_speed=sound, valid=valid, pair=pair, pair_valid=enabled,
                alpha=0. if case in ('quadratic', 'zero_stress') else .75,
                beta=0. if case in ('linear', 'zero_stress') else 1.6)


@pytest.fixture(scope='module')
def compiler():
    return compiled.fresh()


def _compiled(compiler, leaf, data, folder, launches):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    nenv, particles = data['mass'].shape
    slots = data['pair'].shape[1]
    frame = SimpleNamespace(nenv=nenv, **data)
    for name in ('smoothing_length', 'alpha', 'beta'):
        setattr(frame, name, np.broadcast_to(data[name], (nenv,)))
    chunks = {name: [] for name in leaf.writes}
    shapes = ((slots,), (slots,), (slots, 2, 3), (slots,), (particles, 3), (particles, 3), (particles,))
    for args in leaf.batches(frame):
        path = folder / str(next(launches))
        path.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        report = resources(path)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert report['instructions']['DMA'] == leaf.instructions['DMA']
        for name, shape, output in zip(leaf.writes, shapes, outputs, strict=True):
            assert output.shape[:2] == (128, leaf.G) and output.dtype == np.float32
            chunks[name].append(output.reshape(128 * leaf.G, *shape))
    return {name: np.concatenate(parts)[:nenv] for name, parts in chunks.items()}


def _check(data, actual):
    expected = reference(**data)
    assert actual.keys() == expected.keys()
    np.testing.assert_array_equal(actual['approach_speed'] > 0, expected['approach_speed'] > 0)
    inactive = expected['approach_speed'] == 0
    for name in ('approach_speed', 'viscosity', 'pair_force', 'pair_power'):
        np.testing.assert_array_equal(actual[name][inactive].view(np.uint32), 0)
    env, slot = np.nonzero(data['pair_valid'])
    budget = np.zeros_like(expected['force'], np.float64)
    np.add.at(budget, (env[:, None], data['pair'][env, slot]), np.abs(expected['pair_force'][env, slot]))
    for name, truth in expected.items():
        result = actual[name]
        assert result.shape == truth.shape and result.dtype == np.float32
        assert np.isfinite(result).all()
        np.testing.assert_array_equal(result[truth == 0], 0)
        scale = np.abs(truth.astype(np.float64))
        if name == 'force':
            scale = budget
        elif name == 'acceleration':
            scale = np.divide(budget, data['mass'][..., None], out=np.zeros_like(budget), where=budget > 0)
        ratio = np.abs(result.astype(np.float64) - truth) / ((scale + 1) * 16 * np.finfo(np.float32).eps)
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, result[worst], truth[worst])


def _exercise(case, run):
    data = _scene(case, 129 if case == 'replace129' else 1 if case == 'unequal' else 7)
    first = run(data)
    _check(data, first)
    if case == 'reverse':
        assert (first['pair_power'] > 0).all()
        data['vel'] *= -1
        second = run(data)
        _check(data, second)
        for field in second.values():
            np.testing.assert_array_equal(field, 0)
    elif case == 'replace129':
        data['pair'][-1] = [[2, 3], [-1, 999], [4, 2], [1, 3]]
        data['pair_valid'][-1] = [True, False, True, True]
        second = run(data)
        _check(data, second)
        for name in first:
            np.testing.assert_array_equal(first[name][:-1], second[name][:-1])
        assert first['internal_energy_rate'][-1, 0] > 0 and second['internal_energy_rate'][-1, 0] == 0
        assert second['internal_energy_rate'][-1, 2] > 0


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    from neuron_sim.sph.transport.sph_compression_loss import kernel as loss

    _exercise(case, lambda data: loss.sph_compression_loss(**data))


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, compiler, tmp_path):
    from neuron_sim.sph.transport.sph_compression_loss import kernel as loss

    leaf = loss.build(nparticle=5, nslot=4, G=2 if case == 'shared' else 1)
    launches = count()
    _exercise(case, lambda data: _compiled(compiler, leaf, data, tmp_path, launches))


@pytest.mark.simulator
def test_nki_state_commit():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.transport.sph_compression_loss import kernel as loss

    data = _scene('shared', 129)
    model = Model(Option(), dict(nparticle=5, nslot=4), {}, {}, np.float32)
    fields = make_data_class((*loss.BINDING.reads, *loss.BINDING.writes))
    inputs = {name: np.full(129, value, np.float32) if np.isscalar(value) else value for name, value in data.items()}
    initial = {name: np.full_like(value, np.nan) for name, value in reference(**data).items()}
    state = fields(129, np.float32, **inputs, **initial)
    for enabled in (data['pair_valid'], np.zeros_like(data['pair_valid'])):
        data['pair_valid'] = enabled
        state, info = _conv.run_segment(model, state.replace(pair_valid=enabled), loss.BINDING.segment)
        assert info['executed'] == 'simulator' and state.pos is inputs['pos']
        _check(data, {name: getattr(state, name) for name in loss.BINDING.writes})


@pytest.mark.simulator
def test_nki_empty_slots():
    from neuron_sim.sph.transport.sph_compression_loss import kernel as loss

    data = _scene('shared', 7)
    data['pair'] = data['pair'][:, :0]
    data['pair_valid'] = data['pair_valid'][:, :0]
    data['sound_speed'] = 2.
    actual = loss.sph_compression_loss(**data)
    for name, truth in reference(**data).items():
        np.testing.assert_array_equal(actual[name], truth, strict=True)


@pytest.mark.simulator
def test_nki_many_environments():
    from neuron_sim.sph.transport.sph_compression_loss import kernel as loss

    data = _scene('shared', 2048)
    rng = np.random.default_rng(126)
    data['pos'][:] = rng.uniform(-.55, .55, data['pos'].shape)
    data['vel'][:] = rng.normal(size=data['vel'].shape)
    data['pair_valid'][:] = rng.random(data['pair_valid'].shape) > .2
    _check(data, loss.sph_compression_loss(**data, G=2))
