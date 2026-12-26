"""Compare each fused physical launch with the particle reference."""

import math
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from neuron_sim.sph.core.sph_vorticity.reference import sph_vorticity
from neuron_sim.sph.core.sph_vorticity.reference import sph_vorticity as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch, record_property):
    import nki
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.core.sph_vorticity import kernel as device

    records = []
    if request.param == 'level1':
        simulate = nki.simulate

        def trace(function):
            invoke = simulate(function)

            def run(*args):
                outputs = invoke(*args)
                assert len(args) == 11 and len(outputs) == 5
                records.append(('nki.simulate', args[0].shape, args[9].shape))
                return outputs

            return run

        monkeypatch.setattr(nki, 'simulate', trace)
    else:
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled_support.fresh()

        def compiled(kernel, *args):
            folder = tmp_path / str(len(records))
            folder.mkdir()
            started = perf_counter()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
            elapsed = perf_counter() - started
            assert Path(neff).stat().st_size > 0
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert report['instructions']['DMA'] == kernel.instructions['DMA'] == 16
            assert compiler.instruction_counts(folder)['COPY_PREDICATED'] > 0
            assert all(item.shape == args[0].shape and item.dtype == np.float32 for item in outputs)
            records.append(('trn2', elapsed, report, kernel.sbuf_peak, kernel.instructions))
            return outputs

        monkeypatch.setattr(_conv.Kernel, 'simulate_batch', compiled)

    def frame(data):
        before = len(records)
        result = device.sph_vorticity(**data)
        assert len(records) - before == (len(data['pos']) + 127) // 128
        record_property(f'launches_{before}', str(records[before:]))
        return result

    return frame


def _scene(nenv):
    def repeat(values, dtype=np.float32):
        return np.repeat(np.asarray(values, dtype)[None], nenv, axis=0)

    return dict(pos=repeat([[0, 0, 0], [.5, 0, 0], [0, .25, 0], [-.25, 0, .5], [1, 0, 0]]),
                vel=repeat([[-0., 0, 0], [0, 1, .25], [-.25, 0, -.5], [.25, -.5, .25], [1, 2, 3]]),
                mass=repeat([1, 2, 3, 1, 4]), density=repeat([16, 12, 20, 8, 16]),
                smoothing_length=1., epsilon=.375, dt=.125, valid=np.ones((nenv, 5), bool),
                fixed=np.zeros((nenv, 5), bool), pair=repeat(list(combinations(range(5), 2)), np.int32),
                pair_valid=np.ones((nenv, 10), bool))


def _check(actual, expected, data):
    assert actual.keys() == expected.keys()
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        baseline = target[finite].astype(np.float64)
        error = abs(value[finite] - baseline)
        ratio = error / ((1 + abs(baseline)) * (16 * np.finfo(np.float32).eps))
        assert np.all(ratio <= 1), (name, ratio.max(), np.argwhere(finite)[ratio.argmax()])
        if name != 'vel':
            silent = (target == 0).all(axis=-1)
            assert value[silent].tobytes() == target[silent].tobytes(), name
    unchanged = expected['correction'] == 0
    assert actual['vel'][unchanged].tobytes() == data['vel'][unchanged].tobytes()


@pytest.mark.parametrize('mode', ['translation', 'uniform_strength', 'swirl', 'fixed', 'disabled', 'bad_state'])
def test_response(launch, mode):
    data = _scene(7 if mode == 'bad_state' else 1)
    if mode == 'translation':
        data['vel'][:] = [-0., 1.5, -2.]
    elif mode == 'uniform_strength':
        data['mass'][:] = 1
        data['density'][:] = 16
        data['pair_valid'][:, 1:] = False
    elif mode == 'fixed':
        data['fixed'][:, 1] = True
    elif mode == 'disabled':
        data['epsilon'] = 0.
    elif mode == 'bad_state':
        data['vel'][0, 1, 0] = np.nan
        data['pos'][1, 1, 1] = np.inf
        data['mass'][2, 1] = 0
        data['density'][3, 1] = -1
        data['mass'][4, 1] = np.inf
        data['density'][5, 1] = np.nan
        data['valid'][6, 1] = False
    result = launch(data)
    _check(result, reference(**data), data)
    if mode == 'translation':
        assert not result['curl'].any()
    elif mode == 'uniform_strength':
        assert result['curl'].any() and not result['gradient'].any()
    elif mode == 'disabled':
        assert result['gradient'].any() and not result['acceleration'].any()
    elif mode == 'fixed':
        assert result['gradient'][0, 1].any() and not result['correction'][0, 1].any()
        assert result['correction'][0, 0].any()
    elif mode == 'bad_state':
        assert not result['curl'][:, 1].any() and result['curl'][:, 0].any()
    else:
        assert np.all(result['correction'].any(axis=(0, 1)))


@pytest.mark.parametrize('nenv', [7, 129])
def test_heterogeneous_tail(launch, nenv):
    data = _scene(nenv)
    data['smoothing_length'] = 1.125
    data['dt'] = np.linspace(0., .2, nenv, dtype=np.float32)
    data['pair'][1::2, 0] = [2, 1]
    data['pair_valid'][2::3, 2:] = False
    data['fixed'][3::4, 2] = True
    data['pair_valid'][4] = False
    data['pair'][4] = [-81, 900]
    data['pair'][-1, 0] = [3, 2]
    data['vel'][-1, 1] = [.25, -1., .75]
    result = launch(data)
    _check(result, reference(**data), data)
    assert not result['correction'][0].any() and not result['curl'][4].any()
    assert result['correction'][-1].any() and not np.array_equal(result['curl'][0], result['curl'][-1])


def test_two_frames_revoke(launch):
    data = _scene(7)
    first = launch(data)
    expected = reference(**data)
    _check(first, expected, data)
    data['vel'] = first['vel']
    data['pair_valid'][:, 2] = False
    data['pair_valid'][:, [5, 7, 9]] = False
    data['pair'][:, 2] = [-1, -1]
    data['pair_valid'][-1] = False
    second = launch(data)
    _check(second, reference(**dict(data, vel=expected['vel'])), data)
    assert first['curl'][0, 3].any() and not second['curl'][:, 3].any()
    assert not second['gradient'][-1].any() and second['correction'][0].any()


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype):
    return dict(pos=np.array([[[0, 0, 0], [.5, 0, 0], [0, .25, 0], [-.25, 0, .5], [2, 0, 0]]], dtype),
                vel=np.array([[[0, 0, 0], [0, 1, .25], [-.25, 0, -.5], [.25, -.5, .25], [1, 2, 3]]], dtype),
                mass=np.array([[1, 2, 3, 1, 4]], dtype), density=np.array([[16, 12, 20, 8, 16]], dtype),
                smoothing_length=1., epsilon=.375, dt=.125, valid=np.ones((1, 5), bool),
                fixed=np.zeros((1, 5), bool), pair=np.array([list(combinations(range(5), 2))]),
                pair_valid=np.ones((1, 10), bool))


def _cross(left, right):
    return [left[first] * right[second] - left[second] * right[first] for first, second in ((1, 2), (2, 0), (0, 1))]


def _length(vector):
    return math.sqrt(sum(value * value for value in vector))


def _reference(pos, vel, mass, density, smoothing_length, epsilon, dt, valid, fixed, pair, pair_valid):
    pos, vel, mass, density = (field.astype(np.float64) for field in (pos, vel, mass, density))
    curl, gradient, acceleration, correction, curl_sum, grad_sum = (np.zeros_like(pos) for _ in range(6))
    exit_vel = vel.copy()
    radius = float(smoothing_length)
    for env, step in enumerate(np.broadcast_to(dt, (len(pos),))):
        usable = [valid[env, index] and mass[env, index] > 0 and density[env, index] > 0
                  and all(map(math.isfinite, (*point, *vel[env, index], mass[env, index], density[env, index])))
                  for index, point in enumerate(pos[env])]
        edges = []
        for slot, (left, right) in enumerate(pair[env]):
            if not pair_valid[env, slot] or not (usable[left] and usable[right]):
                continue
            for center, source in ((left, right), (right, left)):
                offset = pos[env, source] - pos[env, center]
                squared = sum(value * value for value in offset)
                if squared >= radius * radius:
                    continue
                base = 1 - squared / radius**2
                factor = 945 / (32 * math.pi) / radius**5 * base * base
                volume = mass[env, source] / density[env, source]
                derivative = [volume * (factor * value) for value in offset]
                edges.append((center, source, derivative))
                term = _cross(derivative, vel[env, source] - vel[env, center])
                curl[env, center] += term
                curl_sum[env, center] += np.abs(term)
        for center, source, derivative in edges:
            change = _length(curl[env, source]) - _length(curl[env, center])
            for axis, value in enumerate(derivative):
                gradient[env, center, axis] += value * change
                grad_sum[env, center, axis] += abs(value * change)
        for index, vector in enumerate(gradient[env]):
            length = _length(vector)
            if fixed[env, index] or not length:
                continue
            normal = [value / length for value in vector]
            acceleration[env, index] = [epsilon * value for value in _cross(normal, curl[env, index])]
            correction[env, index] = float(step) * acceleration[env, index]
            exit_vel[env, index] += correction[env, index]
    return (dict(curl=curl, gradient=gradient, acceleration=acceleration, correction=correction, vel=exit_vel),
            dict(curl=curl_sum, gradient=grad_sum, vel=abs(vel) + abs(correction)))


def _reference_check(case):
    expected, scales = _reference(**case)
    saved = {key: value.copy() for key, value in case.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        actual = sph_vorticity(**case)
    for key, value in saved.items():
        np.testing.assert_array_equal(case[key], value, strict=True)
    assert actual.keys() == expected.keys()
    for key, target in expected.items():
        result = actual[key]
        assert result.dtype == case['pos'].dtype and result.shape == target.shape
        finite = np.isfinite(target)
        np.testing.assert_array_equal(result[~finite], target[~finite])
        if result.dtype == np.float64:
            np.testing.assert_array_equal(result, target)
        else:
            bound = 16 * np.finfo(np.float32).eps * (1 + scales.get(key, abs(target))[finite])
            ratio = abs(result[finite] - target[finite]) / bound
            assert np.all(ratio <= 1), key
    unchanged = np.all(expected['correction'] == 0, axis=-1)
    np.testing.assert_array_equal(actual['correction'][unchanged], 0)
    assert actual['vel'][unchanged].tobytes() == case['vel'][unchanged].tobytes()
    return actual


def test_translation(dtype):
    case = _case(dtype)
    case['vel'][:] = [1, -2, .5]
    result = _reference_check(case)
    for key in ('curl', 'gradient', 'acceleration', 'correction'):
        np.testing.assert_array_equal(result[key], 0)


def test_rigid_rotation(dtype):
    case = _case(dtype)
    case['vel'] = np.cross(np.array([0, 0, 2], dtype), case['pos'])
    case['pair_valid'][:, 1:] = False
    case['density'][:] = 16
    result = _reference_check(case)
    assert result['curl'][0, 0, 2] > result['curl'][0, 1, 2] > 0
    assert result['gradient'][0, 0, 0] < 0 and result['correction'][0, 0, 1] > 0
    case['mass'][:] = 1
    uniform = _reference_check(case)
    assert uniform['curl'][0, 0, 2] > 0
    np.testing.assert_array_equal(uniform['gradient'], 0)


def test_nonuniform_swirl(dtype):
    case = _case(dtype)
    result = _reference_check(case)
    assert np.all(np.any(result['correction'][0, :4] != 0, axis=0))
    np.testing.assert_array_equal(result['curl'][0, 4], 0)
    case['fixed'][0, 1] = True
    fixed = _reference_check(case)
    np.testing.assert_array_equal(fixed['curl'], result['curl'])
    np.testing.assert_array_equal(fixed['correction'][0, 0], result['correction'][0, 0])
    np.testing.assert_array_equal(fixed['acceleration'][0, 1], 0)


@pytest.mark.parametrize('field', ['epsilon', 'dt'])
def test_disabled(dtype, field):
    case = _case(dtype)
    case[field] = 0
    result = _reference_check(case)
    assert result['gradient'].any() and result['acceleration'].any() == (field == 'dt')
    np.testing.assert_array_equal(result['correction'], 0)


def test_empty_and_support(dtype):
    case = _case(dtype)
    case['pos'][0, 1] = 0
    case['pos'][0, 2] = [1, 0, 0]
    case['pair_valid'][:, 2:] = False
    case['pair'][:, 2:] = [-123, 999]
    np.testing.assert_array_equal(_reference_check(case)['curl'], 0)
    case['pair'] = case['pair'][:, :0]
    case['pair_valid'] = case['pair_valid'][:, :0]
    np.testing.assert_array_equal(_reference_check(case)['curl'], 0)


@pytest.mark.parametrize(('field', 'value'), [('valid', False), ('mass', -1), ('density', 0), ('density', np.nan),
                                             ('mass', np.inf), ('pos', np.nan), ('vel', -np.inf)])
def test_excluded_neighbor(dtype, field, value):
    case = _case(dtype)
    case[field][0, 2] = value
    result = _reference_check(case)
    assert result['correction'].any()
    np.testing.assert_array_equal(result['curl'][0, 2], 0)


def test_reorder_and_reverse(dtype):
    case = _case(dtype)
    case['pair'][0, -1] = [1, 0]
    original = _reference_check(case)
    order = [3, 0, 4, 2, 1]
    for key in ('pos', 'vel', 'mass', 'density', 'valid', 'fixed'):
        case[key] = case[key][:, order]
    case['pair'] = np.argsort(order)[case['pair'][..., ::-1]]
    for key, result in _reference_check(case).items():
        np.testing.assert_array_equal(result, original[key][:, order])


def test_two_steps(dtype):
    case = _case(dtype)
    results = []
    for _ in range(2):
        graph = sph_cell_neighbors(case['pos'], case['valid'], [0, 0, 0], .5, 1., 10)
        case.update(pair=graph.pair, pair_valid=graph.pair_valid)
        result = _reference_check(case)
        results.append(result)
        case['vel'] = result['vel']
        case['pos'][0, [3, 4]] = case['pos'][0, [4, 3]]
    assert results[0]['curl'][0, 3].any() and not results[1]['curl'][0, 3].any()
    assert results[1]['correction'][0, 4].any()


@pytest.mark.parametrize('count', [7, 129])
def test_environments(dtype, count):
    case = _case(dtype)
    for key, value in case.items():
        if isinstance(value, np.ndarray):
            case[key] = value.repeat(count, axis=0)
    env = np.arange(count)
    case['dt'] = env.astype(dtype) / 512
    case['vel'] *= (1 + case['dt'])[:, None, None]
    case['fixed'][env, env % 5] = True
    case['pair_valid'][env, env % 10] = False
    case['smoothing_length'] = 1.25
    assert _reference_check(case)['correction'][-1].any()


@pytest.mark.parametrize(('field', 'bad'), [('epsilon', -1), ('epsilon', np.nan), ('dt', np.inf), ('dt', -1),
                                           ('smoothing_length', 0), ('smoothing_length', np.inf),
                                           ('pair', [-1, 0]), ('pair', [0, 5]), ('pair', [2, 2])])
def test_invalid_inputs(field, bad):
    case = _case(np.float64)
    if field == 'pair':
        case[field][0, 0] = bad
    else:
        case[field] = bad
    with pytest.raises(ValueError):
        sph_vorticity(**case)
