"""Compare all thermal outputs from both NKI execution levels with the float32 reference.

All-pairs geometry and independent incidence-matrix thermal network.
"""

import itertools
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.coupling.deformable.sph_pbd_heat.reference import sph_pbd_heat
from tests.support import compiled as compile_support

EPS = 16 * np.finfo(np.float32).eps


def _case(envs=1, particles=3, nodes=2):
    def field(values, dtype=np.float32):
        return np.tile(np.array(values, dtype), (envs, 1))

    return dict(pos=np.zeros((envs, particles, 3), np.float32),
                position=np.zeros((envs, nodes, 3), np.float32),
                temperature=field([10, 20, 30][:particles]), node_temperature=field([20, 40][:nodes]),
                heat_capacity=field([2, 4, 3][:particles]), node_heat_capacity=field([3, 5][:nodes]),
                valid=field([True] * particles, bool), node_valid=field([True] * nodes, bool),
                fixed=field([False] * particles, bool), node_fixed=field([False] * nodes, bool),
                smoothing_length=field([1, .75, 1.5][:particles]),
                conductance=np.full(envs, 2, np.float32), dt=np.full(envs, .125, np.float32))


def _compiled(case, folder):
    from neuron_sim.coupling.deformable.sph_pbd_heat import kernel as heat

    compiler = compile_support.fresh()
    envs, particles = case['temperature'].shape
    nodes = case['node_temperature'].shape[1]
    kernel = heat.build(particles=particles, nodes=nodes)
    chunks = {name: [] for name in kernel.writes}
    for batch, args in enumerate(kernel.batches(SimpleNamespace(nenv=envs, **case))):
        path = folder / str(batch)
        path.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size
        for name, output in zip(kernel.writes, outputs, strict=True):
            if name in ('neighbor_valid', 'weight', 'pair_heat_rate'):
                assert output.shape == (128, 1, particles, nodes)
                value = output[:, 0]
            else:
                assert output.shape == (128, 1, nodes if name.startswith('node_') else particles, 1)
                value = output[:, 0, :, 0]
            if name == 'neighbor_valid':
                assert value.dtype == np.int32 and np.isin(value, [0, 1]).all()
                value = value.astype(bool)
            chunks[name].append(value)
    return {name: np.concatenate(parts)[:envs] for name, parts in chunks.items()}


def _compare(case, actual, expected):
    assert actual.keys() == expected.keys()
    assert_array_equal(actual['neighbor_valid'], expected['neighbor_valid'], strict=True)
    distance2 = np.sum((case['pos'][:, :, None] - case['position'][:, None]) ** 2, axis=-1)
    radius2 = case['smoothing_length'][:, :, None] ** 2
    near = np.count_nonzero(np.abs(distance2 - radius2) < EPS * (radius2 + 1))
    assert near <= distance2.size * .01
    for name, reference in expected.items():
        if name == 'neighbor_valid':
            continue
        value = actual[name]
        assert value.dtype == reference.dtype == np.float32 and value.shape == reference.shape
        finite = np.isfinite(reference)
        assert_array_equal(value[~finite], reference[~finite])
        scale = np.abs(reference.astype(np.float64))
        if name in ('heat_rate', 'node_heat_rate', 'fixed_heat', 'node_fixed_heat'):
            scale = np.abs(expected['pair_heat_rate'].astype(np.float64)).sum(axis=1 if 'node' in name else 2)
            if 'fixed' in name:
                scale *= case['dt'][:, None]
        ratio = np.abs(value[finite].astype(np.float64) - reference[finite]) / (EPS * (scale[finite] + 1))
        assert np.all(ratio <= 1), name
        if name in ('temperature', 'node_temperature'):
            prefix = name.removesuffix('temperature')
            unchanged = case[prefix + 'fixed'] | (expected[prefix + 'heat_rate'] == 0) | (case['dt'][:, None] == 0)
            assert_array_equal(value[unchanged].view(np.uint32), case[name][unchanged].view(np.uint32))
        elif name in ('fixed_heat', 'node_fixed_heat'):
            assert_array_equal(value[~case[name.removesuffix('_heat')]], 0)
        elif name in ('weight', 'pair_heat_rate'):
            assert_array_equal(value[~expected['neighbor_valid']], 0)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def advance(request, tmp_path):
    from neuron_sim.coupling.deformable.sph_pbd_heat import kernel as heat

    frames = 0

    def step(case):
        nonlocal frames
        reference = sph_pbd_heat(**case)
        frames += 1
        result = heat.run(**case) if request.param == 'nki' else _compiled(case, tmp_path / str(frames))
        _compare(case, result, reference)
        return result

    return step


@pytest.mark.parametrize('field', ['pos', 'position', 'smoothing_length', 'node_valid'])
def test_kernel_moving_support(advance, field):
    case = _case()
    case['position'][0, 0, 2] = .5
    for inside in (True, False, True):
        if field == 'pos':
            case[field][0, 0, 1] = 0 if inside else 1.25
        elif field == 'position':
            case[field][0, 0, 0] = 0 if inside else 1.25
        elif field == 'smoothing_length':
            case[field][0, 0] = 1 if inside else .25
        else:
            case[field][0, 0] = inside
        result = advance(case)
        assert result['neighbor_valid'][0, 0, 0] == inside
        for name in ('temperature', 'node_temperature'):
            case[name] = result[name]


def test_single_equilibrium(advance):
    case = _case(particles=1, nodes=1)
    case['dt'][:] = 4
    result = advance(case)
    for name in ('temperature', 'node_temperature'):
        assert_array_equal(result[name], 16)


def test_shared_budget_and_reservoirs(advance):
    case = _case(7)
    case['fixed'][1:4, 0] = True
    case['node_fixed'][2:5, 1] = True
    case['dt'][:] = [.125, 1, 8, 0, .25, 4, 1]
    case['conductance'][-1] = 0
    case['node_temperature'][5] = 20
    result = advance(case)
    assert_array_equal(result['pair_heat_rate'][0, :, 0], [20, 0, -20])
    assert result['node_heat_rate'][0, 0] == 0
    assert result['fixed_heat'][2, 0] > 0 > result['node_fixed_heat'][2, 1]


def test_kernel_inactive(advance):
    case = _case(7)
    case['valid'][0, 0] = False
    case['node_valid'][1, 1] = False
    case['pos'][2, 1, 2] = np.nan
    case['position'][3, 0, 1] = np.inf
    case['temperature'][4, 1] = np.nan
    case['node_heat_capacity'][4, 0] = np.inf
    case['heat_capacity'][5] = [0, -1, 2]
    case['smoothing_length'][6] = [-1, np.nan, np.inf]
    result = advance(case)
    assert_array_equal(result['neighbor_valid'].sum((1, 2)), [4, 3, 4, 3, 2, 2, 0])


def test_batch_tail(advance):
    case = _case(129)
    rng = np.random.default_rng(155)
    for name, array in case.items():
        if array.dtype == bool:
            array[:] = rng.random(array.shape) < (.85 if 'valid' in name else .2)
        elif name in ('pos', 'position'):
            array[:] = rng.uniform(-.5, .5, array.shape)
        else:
            array[:] = rng.uniform(.25, 2, array.shape)
    case['valid'][-1] = case['node_valid'][-1] = True
    case['pos'][-1] = case['position'][-1] = 0
    case['smoothing_length'][-1] = [1, .75, 1.5]
    case['position'][-1, 0, 2] = 1
    result = advance(case)
    assert_array_equal(result['neighbor_valid'][-1, :, 0], [False, False, True])


@pytest.fixture(params=[np.float64, np.float32])
def case(request):
    dtype = request.param
    return dict(pos=np.array([[[0, 0, 0], [.5, .25, 0]]], dtype),
                temperature=np.array([[10, 40]], dtype), heat_capacity=np.array([[2, 5]], dtype),
                valid=np.ones((1, 2), bool), fixed=np.zeros((1, 2), bool),
                smoothing_length=np.array([[1, 1.5]], dtype),
                position=np.array([[[0, 0, 0], [0, .5, .25], [1.25, 0, 0]]], dtype),
                node_temperature=np.array([[25, 6, 30]], dtype), node_heat_capacity=np.array([[3, 1, 4]], dtype),
                node_valid=np.ones((1, 3), bool), node_fixed=np.zeros((1, 3), bool),
                conductance=dtype(2), dt=dtype(.125))


def network(case, env):
    def joined(name):
        return np.concatenate((case[name][env], case['node_' + name][env]))

    points = np.vstack((case['pos'][env], case['position'][env])).astype(float)
    count = len(case['pos'][env])
    total = len(points)
    old = joined('temperature').astype(float)
    capacity = joined('heat_capacity').astype(float)
    fixed = joined('fixed')
    enabled = joined('valid') & np.isfinite(old) & np.isfinite(capacity) & (capacity > 0)
    enabled &= np.isfinite(points).all(axis=1)
    radius = np.broadcast_to(case['smoothing_length'], case['valid'].shape)[env].astype(float)
    enabled[:count] &= np.isfinite(radius) & (radius > 0)
    step, peak = (float(np.broadcast_to(case[key], (len(case['pos']),))[env]) for key in ('dt', 'conductance'))
    mask = np.zeros((count, total - count), bool)
    weights = np.zeros(mask.shape)
    edges = []
    near = 0
    for particle, node in itertools.product(range(count), range(count, total)):
        if not (enabled[particle] and enabled[node]):
            continue
        square = math.fsum((left - right)**2 for left, right in zip(points[particle], points[node], strict=True))
        cutoff = radius[particle]**2
        near += int(abs(square - cutoff) <= 16 * np.finfo(np.float32).eps * (cutoff + 1))
        if square < cutoff:
            slot = particle, node - count
            mask[slot] = True
            weights[slot] = (1 - square / cutoff)**3
            edges.append((particle, node))

    incidence = np.zeros((total, len(edges)))
    for column, (particle, node) in enumerate(edges):
        incidence[particle, column] = 1
        incidence[node, column] = -1
    raw = peak * weights[mask]
    free = enabled & ~fixed
    frequency = np.zeros(total)
    frequency[free] = (abs(incidence) @ raw)[free] / capacity[free]
    timescale = abs(incidence).T @ frequency
    drop = -incidence.T @ np.where(enabled, old, 0)
    flux = raw * drop / np.maximum(1., step * timescale)
    pair = np.zeros_like(weights)
    pair[mask] = flux
    rate = incidence @ flux
    magnitude = abs(incidence) @ abs(flux)
    updated = old.copy()
    updated[free] += step * rate[free] / capacity[free]
    reservoir = np.where(fixed, step * rate, 0.)
    expected = dict(neighbor_valid=mask, weight=weights, pair_heat_rate=pair)
    scales = {}
    for prefix, part in (('', slice(count)), ('node_', slice(count, None))):
        expected[prefix + 'temperature'] = updated[part]
        expected[prefix + 'heat_rate'] = rate[part]
        expected[prefix + 'fixed_heat'] = reservoir[part]
        scales[prefix + 'heat_rate'] = magnitude[part]
        scales[prefix + 'fixed_heat'] = np.where(fixed[part], step * magnitude[part], 0.)
    return expected, scales, near, free, old, capacity


def check(case):
    dtype = case['pos'].dtype
    before = {key: value.copy() for key, value in case.items()}
    with np.errstate(all='raise'):
        result = sph_pbd_heat(**case)
    for key, value in before.items():
        np.testing.assert_array_equal(case[key], value)
    eps = 16 * np.finfo(dtype).eps
    worst = {}
    threshold = 0
    for env in range(len(case['pos'])):
        reference, scales, near, free, old, capacity = network(case, env)
        threshold += near
        for key, target in reference.items():
            actual = result[key][env]
            assert result[key].shape == (len(case['pos']), *target.shape)
            if key == 'neighbor_valid':
                assert actual.dtype == bool
                np.testing.assert_array_equal(actual, target)
                continue
            assert actual.dtype == dtype
            finite = np.isfinite(target)
            exact = ~finite | (target == 0)
            np.testing.assert_array_equal(actual[exact], target[exact])
            scale = scales.get(key, abs(target))
            error = abs(actual[finite].astype(float) - target[finite])
            ratio = np.max(error / (eps * (1 + scale[finite])), initial=0.)
            assert ratio <= 1, (key, env, ratio, actual, target)
            worst[key] = max(worst.get(key, 0.), ratio)
        new = np.concatenate((result['temperature'][env], result['node_temperature'][env])).astype(float)
        unchanged = ~free | (old == np.concatenate((reference['temperature'], reference['node_temperature'])))
        assert new[unchanged].tobytes() == old[unchanged].tobytes()
        absorbed = np.concatenate((result['fixed_heat'][env], result['node_fixed_heat'][env])).astype(float)
        expected_new = np.concatenate((reference['temperature'], reference['node_temperature']))
        terms = np.concatenate((capacity[free] * expected_new[free], capacity[free] * old[free],
                                reference['fixed_heat'], reference['node_fixed_heat']))
        residual = capacity[free] @ (new[free] - old[free]) + absorbed.sum()
        ratio = abs(residual) / (eps * (1 + abs(terms).sum()))
        assert ratio <= 1
        worst['balance'] = max(worst.get('balance', 0.), ratio)
    if dtype == np.float32:
        assert 100 * threshold <= result['neighbor_valid'].size
    return result


@pytest.mark.parametrize('fixed,node_fixed,expected', [
    (False, False, (19, 19, 0, 0)), (True, False, (10, 10, 45, 0)),
    (False, True, (25, 25, 0, -30)), (True, True, (10, 25, 120, -120)),
])
def test_equilibrium_limit(case, fixed, node_fixed, expected):
    case['valid'][0, 1] = False
    case['node_valid'][0, 1:] = False
    case['fixed'][0, 0] = fixed
    case['node_fixed'][0, 0] = node_fixed
    case['dt'] = case['pos'].dtype.type(4)
    result = check(case)
    values = [result[key][0, 0] for key in ('temperature', 'node_temperature', 'fixed_heat', 'node_fixed_heat')]
    np.testing.assert_array_equal(values, expected)


@pytest.mark.parametrize('mode', ['shared', 'saturated', 'isothermal', 'insulated', 'zero_step', 'outside'])
def test_shared_network(case, mode):
    if mode == 'saturated':
        case['dt'] *= 128
        case['fixed'][0, 1] = case['node_fixed'][0, 0] = True
    elif mode == 'isothermal':
        case['temperature'][:] = case['node_temperature'][:] = 17
    elif mode == 'insulated':
        case['conductance'] *= 0
    elif mode == 'zero_step':
        case['dt'] *= 0
    elif mode == 'outside':
        case['position'] += 10
    result = check(case)
    assert result['neighbor_valid'].sum() == (0 if mode == 'outside' else 5)
    if mode == 'saturated':
        for name in ('temperature', 'node_temperature'):
            assert np.all((result[name] >= 6) & (result[name] <= 40))


@pytest.mark.parametrize('field', ['pos', 'position', 'smoothing_length'])
def test_reference_moving_support(case, field):
    masks = []
    for shift in (0, 1, 0, 1):
        if field == 'smoothing_length':
            case[field][0] = [1.75, .375] if shift else [1, 1.5]
        else:
            case[field][0, 0, 0] = 1.375 * shift
        result = check(case)
        masks.append(result['neighbor_valid'])
        for key in ('temperature', 'node_temperature'):
            case[key] = result[key]
    assert np.any(masks[0] & ~masks[1])
    assert np.any(~masks[1] & masks[2])
    np.testing.assert_array_equal(masks[:2], masks[2:])


def test_counterflow(case):
    case['position'][:] = case['pos'][:] = 0
    case['temperature'][:] = [10, 30]
    case['node_temperature'][:] = [8, 20, 32]
    case['node_fixed'][0, 1] = True
    result = check(case)
    np.testing.assert_array_equal(result['pair_heat_rate'][0, :, 1], [20, -20])
    assert result['node_fixed_heat'][0, 1] == 0


@pytest.mark.parametrize('prefix', ['', 'node_'])
@pytest.mark.parametrize('field,value', [('valid', False), ('heat_capacity', 0), ('temperature', np.nan),
                                         ('heat_capacity', np.inf), ('heat_capacity', -2)])
def test_reference_inactive(case, prefix, field, value):
    case[prefix + field][0, 0] = value
    case[prefix + 'fixed'][0, 0] = True
    result = check(case)
    assert not result[prefix + 'heat_rate'][0, 0]


def test_padding_and_bad_radii(case):
    case['position'][0, 1] = np.nan
    case['pos'][0, 0] = np.inf
    case['smoothing_length'][0, 1] = 0
    assert not check(case)['neighbor_valid'].any()


@pytest.mark.parametrize('particles,nodes', [(0, 3), (2, 0), (0, 0)])
def test_empty(case, particles, nodes):
    for key, value in case.items():
        if value.ndim:
            count = nodes if key.startswith('node_') or key == 'position' else particles
            case[key] = value[:, :count]
    check(case)


@pytest.mark.parametrize('batch', [7, 129])
def test_batch(case, batch):
    rng = np.random.default_rng(5500 + batch)
    dtype = case['pos'].dtype
    for key, value in case.items():
        shape = (batch, *value.shape[1:])
        if value.dtype == bool:
            case[key] = rng.random(shape) < (.85 if 'valid' in key else .2)
        elif key in ('pos', 'position'):
            case[key] = rng.uniform(-.6, .6, shape).astype(dtype)
        else:
            case[key] = rng.uniform(.25, 2, shape).astype(dtype)
    case['valid'][-1] = case['node_valid'][-1] = True
    case['pos'][-1] = case['position'][-1] = 0
    case['smoothing_length'][-1] = 1
    if batch == 129:
        case['position'][-1, -1, 2] = 1
    result = check(case)
    assert result['neighbor_valid'][-1].sum() == (4 if batch == 129 else 6)
