"""Closed-form exchange, hydrostatic balance and independent solute ledgers.

The kernel cases compare runtime SPH slots and particle commits against the reference on both backends.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.transport.sph_solutal_buoyancy.reference import sph_solutal_buoyancy
from neuron_sim.sph.transport.sph_solutal_buoyancy.reference import sph_solutal_buoyancy as reference
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def case(request):
    dtype = request.param
    pos = np.array([[[0, 0, 0], [.5, 0, 0]]], dtype)
    return dict(pos=pos, vel=np.zeros_like(pos), mass=np.array([[1, 2]], dtype),
                valid=np.ones((1, 2), bool), density=np.ones((1, 2), dtype),
                concentration=np.array([[.75, .25]], dtype), smoothing_length=1, diffusivity=np.pi/45,
                pair=np.array([[[0, 1]]]), pair_valid=np.ones((1, 1), bool),
                reference_concentration=.5, reference_density=8, solutal_coefficient=.25,
                gravity=[0, 0, -8], acceleration=np.zeros_like(pos), dt=.25)


@pytest.mark.parametrize('gravity', [[0, 0, -8], [0, 0, 8], [4, 0, -4], [0, 0, 0]])
def test_binary_exchange(case, gravity):
    case['gravity'] = gravity
    case['vel'][:] = [1, -2, 0]
    case['acceleration'][:] = [0, 1, -1]
    before = {name: value.copy() for name, value in case.items() if isinstance(value, np.ndarray)}
    result = sph_solutal_buoyancy(**case)
    np.testing.assert_array_equal(result['pair_exchange'], [[[-.125, .125]]])
    np.testing.assert_array_equal(result['exchange'], [[-.125, .125]])
    np.testing.assert_array_equal(result['concentration'], [[.625, .3125]])
    np.testing.assert_array_equal(result['density_delta'], [[.25, -.375]])
    buoyancy = np.array([[[2], [-3]]]) * np.array(gravity) / 64
    total = buoyancy + before['acceleration']
    velocity = before['vel'] + total / 4
    np.testing.assert_array_equal(result['buoyancy_acc'], buoyancy)
    np.testing.assert_array_equal(result['buoyancy_force'], buoyancy * before['mass'][..., None])
    np.testing.assert_array_equal(result['acceleration'], total)
    np.testing.assert_array_equal(result['vel'], velocity)
    np.testing.assert_array_equal(result['pos'], before['pos'] + velocity / 4)
    for name, value in before.items():
        np.testing.assert_array_equal(case[name], value)


@pytest.mark.parametrize('level', [0, .5, 1])
def test_uniform(case, level):
    case['concentration'].fill(level)
    result = sph_solutal_buoyancy(**case)
    np.testing.assert_array_equal(result['pair_exchange'], 0)
    np.testing.assert_array_equal(result['concentration'], level)
    np.testing.assert_array_equal(result['density_delta'], 2 * (level - .5))
    np.testing.assert_array_equal(result['vel'][..., 2], (.5 - level) / 2)


@pytest.mark.parametrize('mode', ['empty', 'outside', 'disabled', 'zero_diffusivity', 'zero_step'])
def test_isolated(case, mode):
    if mode == 'empty':
        case.update(pair=np.empty((1, 0, 2), int), pair_valid=np.empty((1, 0), bool))
    elif mode == 'outside':
        case['pos'][0, 1, 0] = 1.25
    elif mode == 'disabled':
        case['pair'].fill(-1)
        case['pair_valid'].fill(False)
    elif mode == 'zero_diffusivity':
        case['diffusivity'] = 0
    else:
        case['dt'] = 0
    result = sph_solutal_buoyancy(**case)
    np.testing.assert_array_equal(result['exchange'], 0)
    np.testing.assert_array_equal(result['concentration'], case['concentration'])
    np.testing.assert_array_equal(result['buoyancy_acc'][..., 2], [[-.5, .5]])
    np.testing.assert_array_equal(result['vel'][..., 2], np.array([[-.5, .5]]) * case['dt'])
    np.testing.assert_array_equal(result['pos'], case['pos'] + case['dt'] * result['vel'])


@pytest.mark.parametrize('reverse', [False, True])
def test_shared_budget(case, reverse):
    pos = np.zeros((1, 3, 3), case['pos'].dtype)
    field = np.array([[.75, 0, .375]])
    case.update(pos=pos, vel=pos.copy(), acceleration=pos.copy(), valid=np.ones((1, 3), bool),
                mass=[[1, 2, 4]], density=[[1, 1, 1]], concentration=1-field if reverse else field,
                pair=[[[0, 1], [2, 0], [1, 0]]], pair_valid=[[True]*3], dt=1)
    result = sph_solutal_buoyancy(**case)
    sign = -1 if reverse else 1
    expected = np.array([[0, .25, .4375]])
    np.testing.assert_array_equal(result['pair_exchange'], sign * np.array([[[-1, 1], [1, -1], [1, -1]]]) / 4)
    np.testing.assert_array_equal(result['exchange'], sign * np.array([[-.75, .5, .25]]))
    np.testing.assert_array_equal(result['concentration'], 1-expected if reverse else expected)
    np.testing.assert_array_equal(result['density_delta'], sign * 2 * (expected - .5))


def test_repeated_unsaturated(case):
    case.update(pair=[[[0, 1], [1, 0]]], pair_valid=[[True, True]])
    result = sph_solutal_buoyancy(**case)
    np.testing.assert_array_equal(result['pair_exchange'], [[[-.125, .125], [.125, -.125]]])
    np.testing.assert_array_equal(result['concentration'], [[.5, .375]])


@pytest.mark.parametrize('field', ['mass', 'density', 'reference_density', 'valid', 'vel'])
def test_frozen_endpoint(case, field):
    if field == 'vel':
        case[field][0, 1, 0] = np.nan
    else:
        case[field] = [[1, 0]]
    result = sph_solutal_buoyancy(**case)
    np.testing.assert_array_equal(result['active'], [[True, False]])
    np.testing.assert_array_equal(result['bad_mass'], [[False, field == 'mass']])
    np.testing.assert_array_equal(result['exchange'], 0)
    np.testing.assert_array_equal(result['pos'][0, 1], case['pos'][0, 1])
    np.testing.assert_array_equal(result['vel'][0, 1], case['vel'][0, 1])
    np.testing.assert_array_equal(result['buoyancy_force'][0, 1], 0)


def _ledger(case, env):
    mass = case['mass'][env].astype(float)
    field = case['concentration'][env].astype(float)
    density = case['density'][env].astype(float)
    requests = []
    for slot, (left, right) in enumerate(case['pair'][env]):
        if not case['pair_valid'][env, slot] or not case['valid'][env, [left, right]].all():
            continue
        donor, receiver = sorted((left, right), key=field.__getitem__, reverse=True)
        distance = math.dist(*case['pos'][env, [left, right]].astype(float))
        radius = case['smoothing_length']
        kernel = 45 * max(radius-distance, 0) / (math.pi * radius**6)
        volume = mass[left]*mass[right] * (1/density[left] + 1/density[right]) / 2
        amount = float(case['dt'][env]) * case['diffusivity'] * kernel * volume * (field[donor]-field[receiver])
        if amount:
            requests.append((slot, donor, receiver, amount))
    pairs = np.zeros_like(case['pair'][env], dtype=float)
    net = np.zeros_like(field)
    for slot, donor, receiver, amount in requests:
        outgoing = math.fsum(edge[3] for edge in requests if edge[1] == donor)
        incoming = math.fsum(edge[3] for edge in requests if edge[2] == receiver)
        sent = min(amount, mass[donor]*field[donor]*(amount/outgoing),
                   mass[receiver]*(1-field[receiver])*(amount/incoming))
        net[donor] -= sent
        net[receiver] += sent
        pairs[slot] = [-sent, sent] if case['pair'][env, slot, 0] == donor else [sent, -sent]
    return pairs, net, field + net/mass


def test_mixed_ledger(case):
    dtype = case['pos'].dtype
    rng = np.random.default_rng(39)
    shape = (129, 5)
    vectors = (*shape, 3)
    edges = np.array([[0, 1], [1, 2], [2, 0], [3, 1], [1, 0], [4, 3]])
    case.update(pos=rng.uniform(-.4, .4, vectors).astype(dtype), vel=rng.uniform(-.1, .1, vectors).astype(dtype),
                acceleration=rng.uniform(-.2, .2, vectors).astype(dtype), mass=rng.uniform(.5, 2, shape).astype(dtype),
                valid=rng.random(shape) > .1, density=rng.uniform(.5, 2, shape).astype(dtype),
                concentration=rng.random(shape).astype(dtype), pair=np.broadcast_to(edges, (129, *edges.shape)),
                pair_valid=rng.random((129, len(edges))) > .15, dt=rng.uniform(.01, .4, 129).astype(dtype),
                diffusivity=.5, smoothing_length=1.25, gravity=rng.uniform(-3, 3, (129, 3)).astype(dtype),
                reference_density=rng.uniform(1, 3, shape).astype(dtype), reference_concentration=.375,
                solutal_coefficient=np.array([.25, 0, -.125, .5, .125], dtype))
    mass = case['mass'].astype(float)
    initial = (mass * case['concentration']).sum(axis=1)
    active = case['valid']
    step = case['dt'].astype(float)[:, None, None]
    for iteration in range(1, 5):
        pairs, net, updated = map(np.stack, zip(*(_ledger(case, env) for env in range(129)), strict=True))
        fraction = np.where(active, case['solutal_coefficient'] * (updated - .375), 0)
        buoyancy = fraction[..., None] * case['gravity'][:, None, :]
        total = np.where(active[..., None], case['acceleration'] + buoyancy, 0)
        velocity = case['vel'] + step * total
        position = case['pos'] + np.where(active[..., None], step * velocity, 0)
        expected = dict(pair_exchange=pairs, exchange=net, concentration=updated, buoyancy_acc=buoyancy,
                        density_delta=case['reference_density'] * fraction, buoyancy_force=mass[..., None]*buoyancy,
                        acceleration=total, vel=velocity, pos=position)
        result = sph_solutal_buoyancy(**case)
        np.testing.assert_array_equal(result['active'], active)
        np.testing.assert_array_equal(result['bad_mass'], False)
        np.testing.assert_array_equal(result['pair_exchange'][..., 0], -result['pair_exchange'][..., 1])
        assert np.all((result['concentration'] >= 0) & (result['concentration'] <= 1))
        for key in ('pos', 'vel', 'concentration'):
            np.testing.assert_array_equal(result[key][~active], case[key][~active])
        for key, target in expected.items():
            actual = result[key]
            assert actual.dtype == dtype and actual.shape == target.shape
            ratio = np.max(abs(actual.astype(float)-target) / (16*np.finfo(dtype).eps*(abs(target)+1)))
            assert ratio <= 1
        final = (mass * result['concentration']).sum(axis=1)
        ratio = np.max(abs(final-initial) / (16*np.finfo(dtype).eps*iteration*(2*initial+1)))
        assert ratio <= 1
        for key in ('pos', 'vel', 'concentration'):
            case[key] = result[key]


def _case(mode, count):
    rng = np.random.default_rng(139)
    shape = (count, 4)
    pos = rng.uniform(-.25, .25, (*shape, 3)).astype('f')
    pairs = np.tile([[0, 1], [0, 2], [3, 0], [1, 0], [0, 1], [2, 3]], (count, 1, 1))
    case = dict(pos=pos, vel=rng.normal(0, .1, pos.shape).astype('f'), mass=rng.uniform(.4, 2, shape).astype('f'),
                valid=np.ones(shape, bool), density=rng.uniform(.5, 2, shape).astype('f'),
                concentration=rng.uniform(0, 1, shape).astype('f'), smoothing_length=1.1, diffusivity=.075,
                pair=pairs, pair_valid=np.ones(pairs.shape[:2], bool), reference_concentration=[.3, .5, .6, .2],
                reference_density=8., solutal_coefficient=[.2, -.1, .3, .12], gravity=[0, 0, -9.81],
                acceleration=rng.normal(0, .2, pos.shape).astype('f'), dt=rng.uniform(.01, .09, count).astype('f'))
    if mode == 'binary':
        pos = np.array([[[0, 0, 0], [.5, 0, 0]]], 'f')
        case.update(pos=pos, vel=np.zeros_like(pos), mass=np.array([[1, 2]], 'f'), valid=np.ones((1, 2), bool),
                    density=np.ones((1, 2), 'f'), concentration=np.array([[.75, .25]], 'f'), smoothing_length=1.,
                    diffusivity=np.pi / 45, pair=pairs[:, :1], pair_valid=case['pair_valid'][:, :1],
                    reference_concentration=.5, solutal_coefficient=.25, gravity=[0, 0, -8],
                    acceleration=np.zeros_like(pos), dt=.25)
    elif mode == 'reverse':
        case['gravity'] = [1, -2, 9.81]
    elif mode in ('give', 'take'):
        case['diffusivity'] = 20.
        case['mass'][:] = [.3, 1, 2, 3]
        case['concentration'][:] = [1, 0, 0, 0] if mode == 'give' else [0, 1, 1, 1]
        case['dt'] = .25
        pos[:, 2] = pos[:, 0]
    elif mode == 'empty':
        case.update(pair=pairs[:, :0], pair_valid=case['pair_valid'][:, :0])
    elif mode == 'outside':
        pos[:, :, 0] = [0, 2, 4, 6]
    elif mode == 'frozen':
        case['mass'][0, 1] = -1
        case['mass'][1, 2] = np.nan
        case['density'][2, 3] = 0
        case['valid'][3, 0] = False
        case['vel'][4, 1, 0] = np.inf
        case['reference_density'] = np.ones(shape, 'f')
        case['reference_density'][5, 3] = 0
        case['concentration'][5, 3] = np.nan
        case['dt'][6] = 0
    elif mode == 'tail':
        case['gravity'] = rng.uniform(-10, 10, (count, 3)).astype('f')
        for env in range(count):
            pairs[env] = rng.permutation(4)[pairs[env]]
        case['pair_valid'] = rng.random(pairs.shape[:2]) > .3
        pairs[~case['pair_valid']] = -1
    elif mode == 'uniform':
        case['concentration'].fill(.5)
    return case


def _compiled(case, expected, folder):
    from neuron_sim.sph.transport.sph_solutal_buoyancy import kernel

    compiler = compiled.namespace()
    data = kernel.prepare(**case)
    leaf = kernel.build(data.mass.shape[1], case['pair'].shape[1])
    chunks = {name: [] for name in leaf.writes}
    for batch, args in enumerate(leaf.batches(data)):
        path = folder / str(batch)
        path.mkdir(parents=True)
        neff, outputs = compiler['compile_trn2'](leaf.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        for name, output in zip(leaf.writes, outputs, strict=True):
            shape = data.pair.shape if name == 'pair_exchange' else expected[name].shape
            chunks[name].append(output.reshape(128, *shape[1:]))
    results = {name: np.concatenate(values)[:data.nenv] for name, values in chunks.items()}
    results['pair_exchange'] = results['pair_exchange'][:, :case['pair'].shape[1]]
    return results


def _check(actual, expected, case):
    assert actual.keys() == expected.keys()
    peak = (0., '', 0)
    for name, wanted in expected.items():
        got = actual[name]
        assert got.shape == wanted.shape
        if wanted.dtype == bool:
            np.testing.assert_array_equal(got, wanted)
            continue
        assert got.dtype == wanted.dtype == np.float32
        finite = np.isfinite(wanted)
        np.testing.assert_array_equal(got[~finite], wanted[~finite])
        assert np.isfinite(got[finite]).all()
        target = wanted[finite].astype('d')
        ratios = np.abs(got[finite] - target) / ((1 + np.abs(target)) * 16 * np.finfo('f').eps)
        if ratios.size:
            env = np.nonzero(finite)[0][ratios.argmax()]
            peak = max(peak, (ratios.max(), name, int(env)))
            assert ratios.max() <= 1, (name, env, ratios.max())
        if name != 'pair_exchange':
            frozen = ~expected['active']
            if name in ('pos', 'vel'):
                frozen = frozen | (np.broadcast_to(case['dt'], (len(frozen),))[:, None] == 0)
            np.testing.assert_array_equal(got[frozen].view('u4'), wanted[frozen].view('u4'))
    pairs = actual['pair_exchange']
    np.testing.assert_array_equal(pairs[..., 0], -pairs[..., 1])
    np.testing.assert_array_equal(pairs[expected['pair_exchange'] == 0], 0)
    active = expected['active']
    mass = np.where(active, case['mass'], 0).astype('d')
    before = (mass * np.where(active, case['concentration'], 0)).sum(axis=1)
    after = (mass * np.where(active, actual['concentration'], 0)).sum(axis=1)
    assert np.all(np.abs(after - before) <= 16 * np.finfo('f').eps * (2 * before + 1))
    assert np.all((actual['concentration'][active] >= 0) & (actual['concentration'][active] <= 1))
    if not np.any(expected['pair_exchange']):
        np.testing.assert_array_equal(actual['concentration'], case['concentration'])
        np.testing.assert_array_equal(actual['exchange'], 0)


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('mode,count', [('dynamic', 1), ('reverse', 7), ('give', 3), ('take', 5), ('empty', 1),
                                        ('outside', 7), ('uniform', 7), ('frozen', 7), ('tail', 129), ('binary', 1)])
def test_solutal(backend, mode, count, tmp_path):
    from neuron_sim.sph.transport.sph_solutal_buoyancy import kernel
    from tests.support.kernel_contract_checks import simulator_only

    case = _case(mode, count)
    for step in range(2 if mode == 'dynamic' else 1):
        expected = reference(**case)
        if backend == 'nki':
            with simulator_only():
                actual = kernel.sph_solutal_buoyancy(**case)
        else:
            actual = _compiled(case, expected, tmp_path / str(step))
        _check(actual, expected, case)
        if mode == 'binary':
            np.testing.assert_allclose(actual['pair_exchange'], [[[-.125, .125]]], rtol=16 * np.finfo('f').eps)
        if mode in ('give', 'take'):
            np.testing.assert_allclose(np.abs(actual['exchange'][:, 0]), .3, rtol=16 * np.finfo('f').eps)
        if mode == 'dynamic':
            assert np.any(actual['concentration'] != case['concentration'])
            case.update({name: actual[name] for name in ('pos', 'vel', 'concentration')})
