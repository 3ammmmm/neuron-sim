"""Independent scalar checks for conservative SPH density exchange.

The kernel cases compare independent float32 trajectories on both simulators.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from neuron_sim.sph.transport.sph_density_diffusion.reference import sph_density_diffusion
from neuron_sim.sph.transport.sph_density_diffusion.reference import sph_density_diffusion as reference
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def case(request):
    dtype = request.param
    return dict(pos=np.array([[[0, 0, 0], [0.5, 0, 0], [0, 0.25, 0.5], [3, 0, 0]]], dtype),
                mass=np.array([[1, 3, 2, 5]], dtype), density=np.array([[2, 4, 1, 7]], dtype),
                smoothing_length=1., diffusivity=0.125, dt=0.0625, valid=np.ones((1, 4), bool),
                pair=np.array([[[0, 1], [2, 0], [1, 2], [-1, 99]]]),
                pair_valid=np.array([[True, True, True, False]]))


def scalar(pos, mass, density, smoothing_length, diffusivity, dt, valid, pair, pair_valid):
    radius = float(smoothing_length)
    steps = np.broadcast_to(dt, (len(pos),))
    endpoints = np.zeros(pair.shape)
    net = np.zeros(density.shape)
    absolute = np.zeros_like(net)
    rate = np.zeros_like(net)
    updated = density.astype(float, copy=True)
    for env in range(len(pos)):
        volumes = {}
        for particle, enabled in enumerate(valid[env]):
            weight = float(mass[env, particle])
            rho = float(density[env, particle])
            if enabled and 0 < weight < math.inf and 0 < rho < math.inf and all(map(math.isfinite, pos[env, particle])):
                volumes[particle] = weight / rho
        for slot, (first, second) in enumerate(pair[env]):
            if not pair_valid[env, slot] or first not in volumes or second not in volumes:
                continue
            delta = [float(pos[env, first, axis]) - float(pos[env, second, axis]) for axis in range(3)]
            distance = math.sqrt(sum(value * value for value in delta))
            kernel = (45 / math.pi / radius**6) * max(radius - distance, 0.)
            for side, (target, source) in enumerate(((first, second), (second, first))):
                difference = float(density[env, source]) - float(density[env, target])
                term = diffusivity * (volumes[target] * volumes[source]) * kernel * difference
                endpoints[env, slot, side] = term
                net[env, target] += term
                absolute[env, target] += abs(term)
        for particle, volume in volumes.items():
            rate[env, particle] = net[env, particle] / volume
            updated[env, particle] += float(steps[env]) * rate[env, particle]
    return dict(pair_exchange=endpoints, exchange=net, density_rate=rate, density=updated), absolute


def check(case, reference_density=None, iteration=1):
    reference = case if reference_density is None else dict(case, density=reference_density)
    expected, absolute = scalar(**reference)
    with np.errstate(all='raise'):
        result = sph_density_diffusion(**case)
    terms = result['pair_exchange']
    np.testing.assert_array_equal(terms[..., 0], -terms[..., 1])
    for name, target in expected.items():
        actual = result[name]
        assert actual.dtype == case['pos'].dtype and actual.shape == target.shape
        if actual.dtype == np.float64:
            np.testing.assert_array_equal(actual, target)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(actual[~finite], target[~finite])
        scale = iteration * (absolute + 1) if name == 'exchange' else abs(target) + 1
        error = abs(actual[finite].astype(float) - target[finite])
        ratio = np.max(error / (16 * np.finfo(np.float32).eps * scale[finite]), initial=0.)
        assert ratio <= 1
    return result, expected['density']


def test_two_particle_decay(case):
    case['pair_valid'][:, 1:] = False
    result, _ = check(case)
    low, high = result['density'][0, :2]
    assert 2 < low < high < 4
    assert result['density_rate'][0, 0] > -result['density_rate'][0, 1] > 0
    np.testing.assert_array_equal(result['density'][:, 2:], case['density'][:, 2:])


def test_uniform(case):
    case['density'].fill(3)
    result, _ = check(case)
    np.testing.assert_array_equal(result['pair_exchange'], 0)
    np.testing.assert_array_equal(result['density'], case['density'])


def test_shared_repeated_and_reversed(case):
    case['pair'][0, 3] = [1, 0]
    case['pair_valid'].fill(True)
    forward, _ = check(case)
    case['pair'] = case['pair'][..., ::-1]
    backward, _ = check(case)
    np.testing.assert_array_equal(backward['pair_exchange'], forward['pair_exchange'][..., ::-1])
    np.testing.assert_array_equal(backward['exchange'], forward['exchange'])
    np.testing.assert_array_equal(backward['density'], forward['density'])


def test_coincident_and_cutoff(case):
    case['pos'][0, 1] = 0
    case['pos'][0, 2] = [0, 0, 1]
    case['pair'][0, 2] = [0, 3]
    result, _ = check(case)
    assert result['pair_exchange'][0, 0, 0] > 0
    np.testing.assert_array_equal(result['pair_exchange'][0, 1:], 0)


def test_no_slots(case):
    case['pair'] = case['pair'][:, :0]
    case['pair_valid'] = case['pair_valid'][:, :0]
    result, _ = check(case)
    np.testing.assert_array_equal(result['density'], case['density'])
    np.testing.assert_array_equal(result['exchange'], 0)


@pytest.mark.parametrize('field', ['dt', 'diffusivity'])
def test_zero_parameter(case, field):
    case[field] = 0
    result, _ = check(case)
    np.testing.assert_array_equal(result['density'], case['density'])
    assert bool(result['exchange'].any()) == (field == 'dt')


@pytest.mark.parametrize(('field', 'value'), [('valid', False), ('mass', 0), ('density', np.nan), ('pos', np.inf)])
def test_excluded_endpoint(case, field, value):
    case[field][0, 0] = value
    result, _ = check(case)
    np.testing.assert_array_equal(result['pair_exchange'][0, :2], 0)
    assert result['pair_exchange'][0, 2, 0] != 0
    np.testing.assert_array_equal(result['density'][:, 0], case['density'][:, 0])


def test_three_steps(case):
    expected = case['density'].copy()
    for iteration in range(1, 4):
        old = case['density'].copy()
        result, expected = check(case, expected, iteration)
        np.testing.assert_array_equal(case['density'], old)
        assert np.ptp(result['density'][0, :3]) < np.ptp(old[0, :3])
        assert result['density'][0, 3] == old[0, 3]
        case['density'] = result['density']


def test_cell_neighbors_129(case):
    rng = np.random.default_rng(16)
    for field in ('pos', 'mass', 'density', 'valid'):
        case[field] = np.repeat(case[field], 129, axis=0)
    case['pos'] += rng.integers(-4, 5, case['pos'].shape) / 32
    case['density'] += rng.integers(0, 9, (129, 4)) / 8
    case['valid'][::3, 1] = False
    case['dt'] = np.arange(129) / 4096
    case['smoothing_length'] = 1.25
    neighbors = sph_cell_neighbors(case['pos'], case['valid'], [0, 0, 0], 1., 1.25, 6)
    case.update(pair=neighbors.pair, pair_valid=neighbors.pair_valid)
    result, _ = check(case)
    np.testing.assert_array_equal(result['density'][0], case['density'][0])
    np.testing.assert_array_equal(result['density'][:, 3], case['density'][:, 3])


@pytest.mark.parametrize(('field', 'value'), [('dt', -1), ('diffusivity', np.inf), ('smoothing_length', 0)])
def test_invalid_parameters(case, field, value):
    case[field] = value
    with pytest.raises(ValueError, match=field):
        sph_density_diffusion(**case)


@pytest.mark.parametrize('ids', [[0, 0], [-1, 0], [0, 4]])
def test_invalid_enabled_pair(case, ids):
    case['pair'][0, 0] = ids
    with pytest.raises(ValueError, match='pair'):
        sph_density_diffusion(**case)


CASES = ('unequal', 'coincident', 'support', 'empty', 'disabled', 'invalid', 'repeated', 'tail', 'steps',
         'zero', 'no_diffusion', 'uniform', 'single_pair', 'balanced', 'complete', 'mixed_dt')


def _case(case):
    nenv = 129 if case == 'tail' else 1 if case == 'unequal' else 7
    rng = np.random.default_rng(116)
    pos = rng.uniform(-.3, .3, (nenv, 5, 3)).astype(np.float32)
    mass = rng.uniform(.25, 2, (nenv, 5)).astype(np.float32)
    density = rng.uniform(.8, 2.5, mass.shape).astype(np.float32)
    valid = np.ones(mass.shape, bool)
    pair = np.tile(np.array([[0, 1], [2, 0], [0, 3], [2, 4], [4, 1]], np.int32), (nenv, 1, 1))
    flags = np.ones(pair.shape[:2], bool)
    step = np.linspace(.01, .03, nenv, dtype=np.float32)
    if case == 'coincident':
        pos[:, 1] = pos[:, 0]
    elif case == 'support':
        pos[:, :3] = [[0, 0, 0], [1, 0, 0], [0, 0, 1.5]]
    elif case == 'empty':
        pair, flags = pair[:, :0], flags[:, :0]
    elif case == 'disabled':
        flags[:, 1:] = False
        pair[:, 1:] = [-1, 2147483647]
        flags[0] = False
    elif case == 'invalid':
        valid[0, 0] = False
        pos[1, 2, 1] = np.nan
        mass[2, 3], mass[3, 4] = np.inf, -1
        density[4, 0], density[5, 1], density[6, 2] = 0, np.nan, np.inf
    elif case == 'repeated':
        pair[:, 2:4] = [[0, 1], [1, 0]]
    elif case == 'tail':
        flags[:] = rng.random(flags.shape) > .3
        pair[::2] = pair[::2, :, ::-1].copy()
        pair[-1, 0], flags[-1, 0] = [3, 1], True
    elif case == 'zero':
        step[:] = 0
    elif case == 'uniform':
        density.fill(1.25)
    elif case == 'single_pair':
        pos, mass, density, valid = (field[:, :2] for field in (pos, mass, density, valid))
        pair, flags = pair[:, :1], flags[:, :1]
        step = np.float32(.025)
    elif case == 'balanced':
        pos[:, :3] = [[0, 0, 0], [.25, 0, 0], [-.25, 0, 0]]
        density[:, :3] = [1., 1.5, .5]
        mass[:, :3] = density[:, :3]
        flags[:, 2:] = False
    elif case == 'complete':
        edges = np.stack(np.triu_indices(mass.shape[1], k=1), axis=-1).astype(np.int32)
        pair = np.tile(edges, (nenv, 1, 1))
        flags = np.ones(pair.shape[:2], bool)
    elif case == 'mixed_dt':
        step[::2] = 0
    coefficient = 0. if case == 'no_diffusion' else .035
    return dict(pos=pos, mass=mass, density=density, smoothing_length=1., diffusivity=coefficient, dt=step,
                valid=valid, pair=pair, pair_valid=flags)


@pytest.fixture(scope='module')
def compiler():
    return compiled.fresh()


def _compiled(compiler, folder, inputs, leaf):
    from neuron_sim.sph.transport.sph_density_diffusion import kernel as diffusion

    data = diffusion._pack(**inputs)
    chunks = {name: [] for name in diffusion.BINDING.writes}
    for batch, args in enumerate(leaf.batches(data)):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, output in zip(chunks, outputs, strict=True):
            if name == 'pair_exchange':
                chunks[name].append(output[:, 0, :inputs['pair'].shape[1], :])
            else:
                chunks[name].append(output[:, 0, :, 0])
    return {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}


def _check(actual, expected, old):
    assert actual.keys() == expected.keys()
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        unchanged = target == old if name == 'density' else target == 0
        np.testing.assert_array_equal(value[unchanged], target[unchanged])
        baseline = target[finite].astype(np.float64)
        error = np.abs(value[finite] - baseline)
        ratio = error / ((np.abs(baseline) + 1) * 16 * np.finfo(np.float32).eps)
        assert ratio.max(initial=0) <= 1, name
    pairs = actual['pair_exchange']
    np.testing.assert_array_equal(pairs[..., 0], -pairs[..., 1])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', CASES)
@pytest.mark.simulator
@pytest.mark.compiled
def test_diffusion(case, level, compiler, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.transport.sph_density_diffusion import kernel as diffusion

    inputs = _case(case)
    leaf = diffusion.build(inputs['mass'].shape[1], max(1, inputs['pair'].shape[1]))
    assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
    expected_density = inputs['density'].copy()
    for iteration in range(3 if case == 'steps' else 1):
        if iteration:
            inputs['smoothing_length'] = .8 + .2 * iteration
            inputs['diffusivity'] = .02 * iteration
            inputs['valid'][::2, 3] = iteration == 2
            inputs['pair_valid'][:, iteration] = False
            inputs['pair'][:, 0] = [iteration, 4]
            inputs['mass'][:, 0] *= 1.1
        expected = reference(**{**inputs, 'density': expected_density})
        if level == 'nki':
            actual = diffusion.sph_density_diffusion(**inputs)
        else:
            actual = _compiled(compiler, tmp_path / str(iteration), inputs, leaf)
        _check(actual, expected, expected_density)
        inputs['density'], expected_density = actual['density'], expected['density']


@pytest.mark.simulator
def test_nki_detect_wrong_sign(monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.transport.sph_density_diffusion import kernel as diffusion

    issue = _conv.Context.issue

    def wrong_sign(context, op, *args):
        return issue(context, 'copy' if op == 'neg' else op, *args)

    monkeypatch.setattr(_conv.Context, 'issue', wrong_sign)
    inputs = _case('unequal')
    actual = diffusion.sph_density_diffusion(**inputs)
    with pytest.raises(AssertionError, match='pair_exchange'):
        _check(actual, reference(**inputs), inputs['density'])
