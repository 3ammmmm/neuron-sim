"""Exercise XSPH on raw NKI batches and the public array interface.

Check the lowered trn2 program on all XSPH scenarios, including the tail batch.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.sph.core.sph_transport_velocity.reference import sph_transport_velocity

CASES = ('opposing', 'translation', 'zero_epsilon', 'zero_dt', 'boundary', 'fixed_pair',
         'disabled', 'isolated', 'support', 'repeated', 'invalid_mass', 'invalid_density',
         'bad_position', 'bad_velocity', 'rebound', 'tail')


def cloud(mode, nenv=None):
    if nenv is None:
        nenv = 129 if mode == 'tail' else (1 if mode == 'opposing' else 7)
    rng = np.random.default_rng(114 + nenv)
    pos = rng.uniform(-.35, .35, (nenv, 5, 3)).astype(np.float32)
    vel = rng.normal(size=pos.shape).astype(np.float32)
    mass = rng.uniform(.25, 3, pos.shape[:2]).astype(np.float32)
    density = rng.uniform(1, 5, mass.shape).astype(np.float32)
    valid = np.ones(mass.shape, bool)
    fixed = np.zeros_like(valid)
    pair = np.tile([[0, 1], [2, 0], [1, 2], [3, 2], [0, 3]], (nenv, 1, 1))
    enabled = np.ones(pair.shape[:2], bool)
    radius, epsilon, step = 1., .25, .125
    if mode == 'opposing':
        pos[0, :2] = [[0, 0, 0], [.5, 0, 0]]
        vel[0, :2] = [[1, 0, 0], [-1, 0, 0]]
        enabled[:, 1:] = False
    elif mode == 'translation':
        vel[:] = [2, -1, .5]
    elif mode == 'zero_epsilon':
        epsilon = 0.
    elif mode == 'zero_dt':
        step = 0.
    elif mode == 'boundary':
        fixed[:, 2] = True
        vel[:, 2] = [3, -4, 5]
    elif mode == 'fixed_pair':
        fixed[:, :2] = True
    elif mode == 'disabled':
        valid[:, 1] = False
        enabled[:, 3] = False
        pair[:, 3] = [-1, 999]
    elif mode == 'isolated':
        enabled[:] = False
    elif mode == 'support':
        pos[:, :3] = [[0, 0, 0], [1, 0, 0], [0, 0, 0]]
        pos[:, 3] = 4
    elif mode == 'repeated':
        pair[:, 1:3] = [[1, 0], [0, 1]]
    elif mode == 'invalid_mass':
        mass[:3, 0] = [np.inf, -2, 0]
    elif mode == 'invalid_density':
        density[:3, 1] = [np.nan, 0, -1]
    elif mode == 'bad_position':
        pos[:3, 2, 1] = [np.inf, np.nan, -np.inf]
    elif mode == 'bad_velocity':
        vel[:3, 0, 2] = [np.nan, -np.inf, np.inf]
    elif mode in ('rebound', 'tail'):
        radius, epsilon = 1.15, .4
        step = np.linspace(0, .2, nenv, dtype=np.float32)
        mass *= 1.5
        density += .75
        pair = np.stack([rng.permutation(5)[pair[row]] for row in range(nenv)])
        enabled[:] = rng.random(enabled.shape) > .15
        fixed[:] = rng.random(fixed.shape) < .2
        enabled[-1] = True
        fixed[-1] = False
    return dict(pos=pos, vel=vel, mass=mass, density=density, smoothing_length=radius, epsilon=epsilon,
                dt=step, valid=valid, fixed=fixed, pair=pair, pair_valid=enabled)


def check(case, actual):
    expected = sph_transport_velocity(**case)
    assert actual.keys() == expected.keys()
    terms = expected['pair_correction'].astype(np.float64)
    magnitude = np.zeros_like(case['pos'], dtype=np.float64)
    env, slot = np.nonzero(case['pair_valid'])
    np.add.at(magnitude, (env[:, None], case['pair'][env, slot]), abs(terms[env, slot]))
    frozen = case['fixed'] | ~case['valid']
    for scalar in ('mass', 'density'):
        frozen |= ~np.isfinite(case[scalar]) | (case[scalar] <= 0)
    for field in ('pos', 'vel'):
        frozen |= ~np.isfinite(case[field]).all(axis=-1)
    for name, reference in expected.items():
        result = actual[name]
        assert result.dtype == np.float32 and result.shape == reference.shape
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(result[~finite], reference[~finite])
        scale = magnitude if name == 'correction' else abs(reference.astype(np.float64))
        ratios = np.zeros_like(scale)
        ratios[finite] = abs(result[finite].astype(np.float64) - reference[finite]) / (
            16 * np.finfo(np.float32).eps * (scale[finite] + 1))
        assert ratios.max(initial=0.) <= 1, name
        if name in ('weight', 'pair_correction', 'correction'):
            np.testing.assert_array_equal(result[reference == 0], 0.)
        if name in ('pos', 'transport_vel', 'vel'):
            unchanged = frozen.copy()
            if name == 'vel':
                unchanged[:] = True
            if name == 'pos':
                unchanged |= np.asarray(case['dt']).reshape(-1, 1) == 0
            np.testing.assert_array_equal(result[unchanged].view(np.uint32), reference[unchanged].view(np.uint32))


def exercise(kernel, case, launch):
    nenv = len(case['pos'])
    data = SimpleNamespace(nenv=nenv, **case)
    for field in ('smoothing_length', 'epsilon', 'dt'):
        setattr(data, field, np.broadcast_to(case[field], (nenv,)))
    chunks = {name: [] for name in kernel.writes}
    width = 128 * kernel.G
    for batch, args in enumerate(kernel.batches(data)):
        outputs = launch(batch, args)
        for name, result in zip(kernel.writes, outputs, strict=True):
            tail = {'weight': (5, 1), 'pair_correction': (5, 6)}.get(name, (5, 3))
            assert result.shape == (128, kernel.G, *tail) and result.dtype == np.float32
            chunks[name].append(result.reshape(width, *tail))
    actual = {}
    for name, blocks in chunks.items():
        assert len(blocks) == (nenv + width - 1) // width
        physical = np.concatenate(blocks)
        padding = physical[nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(physical[0], padding.shape))
        shape = {'weight': (5,), 'pair_correction': (5, 2, 3)}.get(name, (5, 3))
        actual[name] = physical[:nenv].reshape(nenv, *shape)
    check(case, actual)
    return actual


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.sph.core.sph_transport_velocity import kernel as transport

    return transport.build(5, 5)


@pytest.mark.simulator
@pytest.mark.parametrize('mode', CASES)
def test_transport(kernel, mode):
    result = exercise(kernel, cloud(mode), lambda batch, args: kernel.simulate_batch(*args))
    if mode == 'opposing':
        assert result['correction'][0, 0, 0] < 0 < result['correction'][0, 1, 0]
    if mode == 'boundary':
        assert np.any(result['pair_correction'][:, 1, 1])


@pytest.mark.simulator
@pytest.mark.parametrize('slots', [0, 1, 5])
def test_array_interface(slots):
    from neuron_sim.sph.core.sph_transport_velocity import kernel as transport

    case = cloud('rebound')
    for name in ('pair', 'pair_valid'):
        case[name] = case[name][:, :slots]
    check(case, transport.run(**case, G=2))


@pytest.mark.simulator
@pytest.mark.parametrize(('field', 'value'), [('dt', -1), ('epsilon', np.inf), ('smoothing_length', 0),
                                              ('pair', [[[0, 0]] * 5]), ('mass', [1])])
def test_invalid_input(field, value):
    from neuron_sim.sph.core.sph_transport_velocity import kernel as transport

    case = cloud('opposing')
    case[field] = value
    with pytest.raises(ValueError):
        transport.run(**case)


@pytest.fixture(scope='module')
def compiled_kernel():
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.sph.core.sph_transport_velocity.kernel import build

    program = build(5, 5)
    assert 0 < program.sbuf_peak <= CAPACITY
    return program


@pytest.mark.compiled
@pytest.mark.parametrize('mode', CASES)
def test_compiled_transport(compiled_kernel, mode, monkeypatch, tmp_path):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support.compiled import compile_trn2

    def launch(batch, args):
        folder = tmp_path / str(batch)
        folder.mkdir()
        neff, outputs = compile_trn2(compiled_kernel.function, *args, artifacts_dir=str(folder),
                                     simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    exercise(compiled_kernel, cloud(mode), launch)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype):
    return dict(pos=np.array([[[0, 0, 0], [0.5, 0, 0], [0, 0.25, 0], [3, 0, 0]]], dtype),
                vel=np.array([[[1, 0, 0], [-1, 0, 0], [0, 2, -1], [1, 2, 3]]], dtype),
                mass=np.array([[1, 3, 2, 4]], dtype), density=np.array([[4, 8, 3, 5]], dtype),
                smoothing_length=1., epsilon=0.25, dt=0.125, valid=np.ones((1, 4), bool),
                fixed=np.zeros((1, 4), bool), pair=np.array([[[0, 1], [2, 0], [1, 2]]]),
                pair_valid=np.ones((1, 3), bool))


def _reference(pos, vel, mass, density, smoothing_length, epsilon, dt, valid, fixed, pair, pair_valid):
    pos, vel, mass, density = (field.astype(np.float64) for field in (pos, vel, mass, density))
    weight = np.zeros(pair_valid.shape)
    terms = np.zeros((*pair.shape, 3))
    correction = np.zeros_like(pos)
    magnitude = np.zeros_like(pos)
    displacement = np.zeros_like(pos)
    transport, advanced = vel.copy(), pos.copy()
    radius = float(smoothing_length)
    for env, step in enumerate(np.broadcast_to(dt, (len(pos),))):
        usable = [valid[env, index] and mass[env, index] > 0 and density[env, index] > 0
                  and all(map(math.isfinite, (*point, *vel[env, index], mass[env, index], density[env, index])))
                  for index, point in enumerate(pos[env])]
        for slot, (left, right) in enumerate(pair[env]):
            if not pair_valid[env, slot] or not (usable[left] and usable[right]):
                continue
            squared = 0.
            for axis in range(3):
                difference = pos[env, left, axis] - pos[env, right, axis]
                squared += difference * difference
            if squared >= radius**2:
                continue
            shape = 1 - squared / radius**2
            kernel = 315 / (64 * math.pi) / radius**3 * (shape * shape * shape)
            weight[env, slot] = kernel
            for side, (target, source) in enumerate(((left, right), (right, left))):
                if fixed[env, target]:
                    continue
                average = (density[env, source] + density[env, target]) / 2
                scale = float(epsilon) * kernel / average * mass[env, source]
                for axis in range(3):
                    term = scale * (vel[env, source, axis] - vel[env, target, axis])
                    terms[env, slot, side, axis] = term
                    correction[env, target, axis] += term
                    magnitude[env, target, axis] += abs(term)
        for index, active in enumerate(usable):
            if active and not fixed[env, index]:
                transport[env, index] += correction[env, index]
                displacement[env, index] = float(step) * transport[env, index]
                advanced[env, index] += displacement[env, index]
    results = dict(weight=weight, pair_correction=terms, correction=correction,
                   transport_vel=transport, pos=advanced, vel=vel)
    scales = dict(correction=magnitude, transport_vel=abs(vel) + abs(correction),
                  pos=abs(pos) + abs(displacement))
    return results, scales


def _check(case):
    expected, scales = _reference(**case)
    original = {key: value.copy() for key, value in case.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        actual = sph_transport_velocity(**case)
    for key, value in original.items():
        np.testing.assert_array_equal(case[key], value, strict=True)
    assert actual.keys() == expected.keys()
    for key, reference in expected.items():
        result = actual[key]
        assert result.shape == reference.shape and result.dtype == case['pos'].dtype
        if result.dtype == np.float64 or key == 'vel':
            np.testing.assert_array_equal(result, reference, err_msg=key)
            continue
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(result[~finite], reference[~finite])
        bound = 16 * np.finfo(np.float32).eps * (scales.get(key, abs(reference))[finite] + 1)
        ratio = np.max(abs(result[finite] - reference[finite]) / bound, initial=0.)
        assert ratio <= 1, key
    frozen = case['fixed'] | ~case['valid']
    np.testing.assert_array_equal(actual['pos'][frozen], case['pos'][frozen])
    np.testing.assert_array_equal(actual['transport_vel'][frozen], case['vel'][frozen])
    np.testing.assert_array_equal(actual['correction'][frozen], 0)
    return actual


def test_opposing_unequal_mass(dtype):
    case = _case(dtype)
    case['pair_valid'][0, 1:] = False
    result = _check(case)
    assert result['correction'][0, 0, 0] < 0 < result['correction'][0, 1, 0]
    assert not np.shares_memory(result['vel'], result['transport_vel'])
    np.testing.assert_array_equal(result['correction'][0, 2:], 0)


@pytest.mark.parametrize('mode', ['translation', 'zero', 'empty'])
def test_ballistic(dtype, mode):
    case = _case(dtype)
    if mode == 'translation':
        case['vel'][:] = [2, -1, 0.5]
    elif mode == 'zero':
        case['epsilon'] = 0
    else:
        case['pair'] = case['pair'][:, :0]
        case['pair_valid'] = case['pair_valid'][:, :0]
    result = _check(case)
    np.testing.assert_array_equal(result['pair_correction'], 0)
    np.testing.assert_array_equal(result['transport_vel'], case['vel'])
    np.testing.assert_array_equal(result['pos'], case['pos'] + case['dt'] * case['vel'])


def test_moving_boundary(dtype):
    case = _case(dtype)
    case['fixed'][0, 2] = True
    case['vel'][0, :2] = 0
    for speed in (2, -3):
        case['vel'][0, 2, 1] = speed
        result = _check(case)
        assert result['transport_vel'][0, 0, 1] * speed > 0
        case.update(pos=result['pos'], vel=result['vel'])


def test_support_padding_and_repeats(dtype):
    case = _case(dtype)
    case['pos'][0, 1:3] = [[0, 0, 0], [1, 0, 0]]
    case['pair'] = np.array([[[0, 1], [1, 0], [0, 2], [3, 1], [-1, 99]]])
    case['pair_valid'] = np.array([[True, True, True, True, False]])
    result = _check(case)
    np.testing.assert_array_equal(result['weight'][0, 2:], 0)
    np.testing.assert_array_equal(result['pair_correction'][0, 2:], 0)


@pytest.mark.parametrize(('field', 'value'), [('mass', 0), ('mass', np.inf), ('density', -1), ('density', np.nan),
                                              ('valid', False), ('pos', np.inf), ('vel', np.nan)])
def test_invalid_endpoint(dtype, field, value):
    case = _case(dtype)
    case[field][0, 1] = value
    result = _check(case)
    np.testing.assert_array_equal(result['pos'][0, 1], case['pos'][0, 1])
    np.testing.assert_array_equal(result['transport_vel'][0, 1], case['vel'][0, 1])
    np.testing.assert_array_equal(result['weight'][0, [0, 2]], 0)
    assert result['weight'][0, 1] > 0


@pytest.mark.parametrize('count', [7, 129])
def test_batched_cloud(dtype, count):
    rng = np.random.default_rng(1400 + count)
    case = _case(dtype)
    for key, value in case.items():
        if isinstance(value, np.ndarray):
            case[key] = np.repeat(value, count, axis=0)
    case['pos'] = rng.uniform(-0.75, 0.75, (count, 4, 3)).astype(dtype)
    case['vel'] = rng.normal(size=(count, 4, 3)).astype(dtype)
    case['mass'] = rng.uniform(0.25, 3, (count, 4)).astype(dtype)
    case['density'] = rng.uniform(1, 5, (count, 4)).astype(dtype)
    case['fixed'] = rng.random((count, 4)) < 0.2
    case['pair_valid'] = rng.random((count, 3)) < 0.85
    case['dt'] = np.linspace(0, 0.1, count, dtype=dtype)
    case['smoothing_length'] = 1.25
    result = _check(case)
    np.testing.assert_array_equal(result['pos'][0], case['pos'][0])


@pytest.mark.parametrize(('key', 'bad'), [('epsilon', -1), ('epsilon', np.nan), ('smoothing_length', 0),
                                          ('dt', np.inf), ('dt', -1), ('pair', [[[0, 4], [1, 2], [1, 3]]]),
                                          ('pair', [[[1, 1], [0, 2], [0, 3]]]), ('density', [1, 2])])
def test_reject_invalid(key, bad):
    case = _case(np.float64)
    case[key] = bad
    with pytest.raises(ValueError):
        sph_transport_velocity(**case)
