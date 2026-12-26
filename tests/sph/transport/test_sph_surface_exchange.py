"""Scalar all-particle checks for free-surface heat exchange.

Compare both NKI execution paths against the float32 reference batch.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from neuron_sim.sph.transport.sph_surface_exchange.reference import sph_surface_exchange


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_case(dtype, positions, environments=1):
    shape = (environments, len(positions))
    pos = np.broadcast_to(np.asarray(positions, dtype=dtype).reshape(-1, 3), (*shape, 3)).copy()
    valid = np.ones(shape, bool)
    neighbors = sph_cell_neighbors(pos, valid, np.zeros(3), 1, 1, len(positions)**2)
    return dict(pos=pos, mass=np.ones(shape, dtype), density=np.full(shape, 4, dtype),
                temperature=np.full(shape, 300, dtype), heat_capacity=np.full(shape, 16, dtype),
                valid=valid, boundary=np.zeros(shape, bool), pair=neighbors.pair, pair_valid=neighbors.pair_valid,
                smoothing_length=1, ambient_temperature=320, convection_coefficient=3, emissivity=.75,
                dt=.125, gradient_threshold=.001)


def _scalar(case):
    pos = case['pos'].astype(float)
    shape = pos.shape[:2]
    radius = float(case['smoothing_length'])
    volume = case['mass'].astype(float) / case['density']
    result = {name: np.zeros(shape, bool) for name in ('surface', 'isolated', 'covered', 'exposed')}
    for name in ('area', 'convection_rate', 'radiation_rate', 'heat_rate', 'heat'):
        result[name] = np.zeros(shape)
    result['gradient'] = np.zeros_like(pos)
    result['temperature'] = case['temperature'].astype(float)
    totals = np.zeros(len(pos))
    for env, points in enumerate(pos):
        ambient, coefficient, emission, step = (
            float(np.broadcast_to(case[key], (len(pos),))[env])
            for key in ('ambient_temperature', 'convection_coefficient', 'emissivity', 'dt'))
        for index, point in enumerate(points):
            row = env, index
            if not case['valid'][row] or case['boundary'][row]:
                continue
            walls = []
            count = 0
            gradient = result['gradient'][row]
            for other, sample in enumerate(points):
                if other == index or not case['valid'][env, other]:
                    continue
                distance = math.dist(point, sample)
                if distance >= radius:
                    continue
                if case['boundary'][env, other]:
                    walls.append(sample)
                    continue
                count += 1
                slope = 945 * (radius**2 - distance**2)**2 / (32 * math.pi * radius**9)
                for axis in range(3):
                    gradient[axis] += volume[env, other] * (sample[axis] - point[axis]) * slope
            magnitude = math.hypot(*gradient)
            if count and magnitude <= case['gradient_threshold']:
                continue
            result['surface'][row] = True
            result['isolated'][row] = not count
            if any(not count or sum((point[axis] - wall[axis]) * gradient[axis] for axis in range(3)) > 0
                   for wall in walls):
                result['covered'][row] = True
                continue
            result['exposed'][row] = True
            sphere_radius = (3 * volume[row] / (4 * math.pi))**(1 / 3)
            area = volume[row] * magnitude if count else 4 * math.pi * sphere_radius**2
            old = result['temperature'][row]
            convection = coefficient * (ambient - old) * area
            radiation = 5.670374419e-8 * (ambient**4 - old**4) * emission * area
            energy = (convection + radiation) * step
            result['area'][row] = area
            result['convection_rate'][row] = convection
            result['radiation_rate'][row] = radiation
            result['heat_rate'][row] = convection + radiation
            result['heat'][row] = energy
            result['temperature'][row] += energy / case['heat_capacity'][row]
            totals[env] += energy
    result['external_heat'] = totals
    return result


def _check(case):
    expected = _scalar(case)
    actual = sph_surface_exchange(**case)
    dtype = case['pos'].dtype
    limit = 16 * np.finfo(dtype).eps
    assert actual.keys() == expected.keys()
    for name, reference in expected.items():
        value = actual[name]
        assert value.shape == reference.shape
        if reference.dtype == bool:
            assert value.dtype == bool
            np.testing.assert_array_equal(value, reference)
            continue
        assert value.dtype == dtype
        np.testing.assert_array_equal(value[reference == 0], 0)
        scale = abs(expected['heat']).sum(axis=1) if name == 'external_heat' else abs(reference)
        ratio = abs(value.astype(float) - reference) / (limit * (1 + scale))
        assert np.all(ratio <= 1), name
    unchanged = expected['heat'] == 0
    assert actual['temperature'][unchanged].tobytes() == case['temperature'][unchanged].tobytes()
    return actual


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_mixed_batch(dtype, environments):
    case = _reference_case(dtype, [[0, 0, 0], [.5, 0, 0], [-.5, 0, 0], [1.25, 0, 0], [3, 2, 0],
                                   [5, 0, 0], [5.25, .5, -.25], [5.5, -.25, .125], [7, 0, 0]], environments)
    case['boundary'][:, 3] = True
    case['valid'][:, -1] = False
    case['smoothing_length'] = .9375
    case['mass'][:, 5:8] = [1.5, .75, 2]
    case['density'][:, 5:8] = [3, 5, 7]
    case['temperature'][:, 5:8] = [290, 322, 310]
    case['heat_capacity'][:] = np.arange(1, 10) * 4
    batch = np.arange(environments, dtype=dtype)
    case['ambient_temperature'] = 275 + batch % 61
    case['emissivity'] = (batch % 9) / 8
    case['convection_coefficient'] = 1 + batch % 5
    case['dt'] = (1 + batch % 4) / 32
    case['boundary'][1::2, 3] = False
    result = _check(case)
    np.testing.assert_array_equal(result['surface'][0], [False, True, True, False, True, True, True, True, False])
    np.testing.assert_array_equal(result['covered'][0], [False, True, False, False, False, False, False, False, False])
    assert result['isolated'][0, 4]
    assert not result['exposed'][:, 0].any()
    assert np.all(result['area'][1::2, 1] > 0)
    capacity = case['heat_capacity'].astype(float)
    before = capacity * case['temperature']
    after = capacity * result['temperature']
    residual = (after - before).sum(axis=1) - result['external_heat']
    scale = (abs(before) + abs(after)).sum(axis=1) + abs(result['external_heat'])
    assert np.all(abs(residual) <= 16 * np.finfo(dtype).eps * (scale + 1))


@pytest.mark.parametrize('coefficient, emission', [(0, 0), (4, 0), (0, 1), (4, .5)])
def test_hot_cold_equilibrium(dtype, coefficient, emission):
    case = _reference_case(dtype, [[0, 0, 0], [2, 0, 0]], 3)
    case.update(ambient_temperature=[270, 300, 330], convection_coefficient=coefficient, emissivity=emission)
    case['heat_capacity'][:, 1] *= 4
    result = _check(case)
    assert result['isolated'].all()
    for field, strength in [('convection_rate', coefficient), ('radiation_rate', emission),
                            ('heat', coefficient + emission)]:
        signs = np.array([-1, 0, 1]) if strength else np.zeros(3)
        np.testing.assert_array_equal(np.sign(result[field]), np.repeat(signs[:, None], 2, axis=1))
    np.testing.assert_array_equal(result['external_heat'][1], 0)


def test_boundary_direction_and_union(dtype):
    case = _reference_case(dtype, [[-.25, 0, 0], [0, 0, 0], [.5, 0, 0], [.75, 0, 0], [2, 0, 0], [2, .5, 0]])
    case['boundary'][0] = [True, False, False, True, False, True]
    case['valid'][0, 0] = False
    result = _check(case)
    np.testing.assert_array_equal(result['covered'], [[False, False, True, False, True, False]])
    assert result['area'][0, 1] > 0
    case['valid'][0, 0] = True
    result = _check(case)
    np.testing.assert_array_equal(result['heat'], 0)


def test_cutoff_coincidence_and_threshold(dtype):
    case = _reference_case(dtype, [[0, 0, 0], [0, 0, 0], [.5, 0, 0], [2, 0, 0], [2.75, 0, 0], [3.625, 0, 0]])
    case.update(smoothing_length=.75, gradient_threshold=10)
    result = _check(case)
    np.testing.assert_array_equal(result['isolated'], [[False, False, False, True, True, True]])
    assert not result['surface'][0, :3].any()
    assert result['gradient'][0, 0, 0] > 0


def test_zero_step_and_reversed_slots(dtype):
    case = _reference_case(dtype, [[0, 0, 0], [.5, 0, 0]])
    case.update(dt=0, pair=np.array([[[1, 0], [-55, 99]]]), pair_valid=[[True, False]])
    result = _check(case)
    assert np.all(result['heat_rate'] > 0)
    np.testing.assert_array_equal(result['heat'], 0)


def test_slots_control_neighborhood(dtype):
    case = _reference_case(dtype, [[0, 0, 0], [.5, 0, 0], [-.5, 0, 0]])
    case.update(pair=np.array([[[0, 1], [1, 0], [0, 2]]]), pair_valid=[[True, True, False]])
    result = sph_surface_exchange(**case)
    np.testing.assert_array_equal(result['isolated'], [[False, False, True]])
    expected = 2 * .25 * .5 * 945 / (32 * math.pi) * .75**2
    error = abs(result['gradient'][0, :, 0].astype(float) - [expected, -expected, 0])
    assert np.all(error <= 16 * np.finfo(dtype).eps * (1 + expected))


def test_inactive_and_wall_placeholders(dtype):
    case = _reference_case(dtype, [[0, 0, 0], [.25, 0, 0], [.5, 0, 0], [.75, 0, 0], [.125, 0, 0]])
    case['mass'][0, 1] = 0
    case['density'][0, 2] = np.nan
    case['heat_capacity'][0, 3] = -1
    case['boundary'][0, 4] = True
    case['temperature'][0, 4] = np.nan
    with np.errstate(all='raise'):
        result = sph_surface_exchange(**case)
    np.testing.assert_array_equal(result['isolated'], [[True, False, False, False, False]])
    np.testing.assert_array_equal(result['covered'], result['isolated'])
    np.testing.assert_array_equal(result['temperature'], case['temperature'])
    np.testing.assert_array_equal(result['heat_rate'], 0)


def test_empty(dtype):
    _check(_reference_case(dtype, []))


@pytest.mark.parametrize('field, value', [('pair', [[[0, 0]]]), ('pair', [[[-1, 1]]]), ('pair', [[[1, 2]]]),
                                          ('dt', -1), ('emissivity', 1.1), ('ambient_temperature', -1),
                                          ('convection_coefficient', np.nan), ('smoothing_length', 0)])
def test_invalid_inputs(dtype, field, value):
    case = _reference_case(dtype, [[0, 0, 0], [.5, 0, 0]])
    case.update(pair=[[[0, 1]]], pair_valid=[[True]])
    case[field] = value
    with pytest.raises(ValueError):
        sph_surface_exchange(**case)


def _kernel_case(mode, nenv):
    pos = np.array([[0, 0, 0], [.25, .125, 0], [.375, -.25, .25], [-.25, 0, 0],
                    [2, .25, 0], [2.25, .5, .125]], np.float32)
    pos = np.tile(pos, (nenv, 1, 1))
    index = np.arange(nenv, dtype=np.float32)
    pos[:, 1, 2] += index / 1024
    mass = np.tile(np.array([1, 2, .75, 1.5, 1.25, .5], np.float32), (nenv, 1))
    density = mass + .75
    temperature = 280 + mass * 20 + index[:, None] / 4
    capacity = 20 + density * 11
    valid = np.ones_like(mass, bool)
    boundary = np.zeros_like(valid)
    boundary[:, 3] = True
    pair = np.tile(np.array([[0, 1], [2, 1], [0, 2], [3, 0], [1, 3], [2, 3], [0, 4], [5, 4]], np.int32),
                   (nenv, 1, 1))
    enabled = np.ones(pair.shape[:2], bool)
    case = dict(pos=pos, mass=mass, density=density, temperature=temperature, heat_capacity=capacity,
                valid=valid, boundary=boundary, pair=pair, pair_valid=enabled, smoothing_length=1.125,
                ambient_temperature=298 + index / 8, convection_coefficient=3 + index / 16,
                emissivity=.72, dt=.125, gradient_threshold=.01)
    if mode == 'adiabatic':
        case.update(convection_coefficient=0, emissivity=0)
    elif mode == 'hot':
        case.update(ambient_temperature=410, emissivity=0)
    elif mode == 'cold':
        case.update(ambient_temperature=220, convection_coefficient=0)
    elif mode == 'isolated':
        case.update(pair=pair[:, :0], pair_valid=enabled[:, :0])
    elif mode == 'cutoff':
        enabled[:, :3] = False
        pos[:, 5] = pos[:, 4] + [1.125, 0, 0]
        temperature[:, 5] = case['ambient_temperature']
    elif mode == 'threshold':
        pos[:, 5] = pos[:, 4]
        case.update(gradient_threshold=1.5, dt=0)
    elif mode == 'invalid':
        enabled[:, 6] = False
        pair[:, 6] = [-123, 999999]
        valid[:, 2] = False
        pos[:, 2] = np.nan
        mass[:, 3] = np.nan
        density[:, 5] = np.inf
        capacity[:, 1] = 0
        temperature[:, 2] = np.nan
        temperature[:, 3] = -7
    elif mode == 'tail':
        boundary[1::2, 5] = True
        enabled[::3, 0] = False
        valid[::5, 1] = False
        case.update(dt=index / 256, emissivity=index / 128)
    return case


def _compare(outputs, expected, case, start, size):
    from neuron_sim.sph.transport.sph_surface_exchange import kernel as device

    assert tuple(expected) == device.BINDING.writes
    worst = 0.
    for (name, reference), raw in zip(expected.items(), outputs, strict=True):
        target = reference[start:start + size]
        count = case['mass'].shape[1]
        shape = (128, 1, 1, 1) if name == 'external_heat' else (128, 1, count, 3 if name == 'gradient' else 1)
        assert raw.shape == shape
        actual = raw[:size].reshape(target.shape)
        if target.dtype == bool:
            np.testing.assert_array_equal(actual, target.astype(np.int32), strict=True, err_msg=name)
            continue
        assert target.dtype == actual.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(actual[~finite], target[~finite], err_msg=name)
        if name == 'temperature':
            fixed = expected['heat'][start:start + size] == 0
            original = case['temperature'][start:start + size]
            np.testing.assert_array_equal(actual[fixed].view(np.uint32), original[fixed].view(np.uint32))
        if name in ('area', 'convection_rate', 'radiation_rate', 'heat_rate', 'heat'):
            np.testing.assert_array_equal(actual[target == 0], 0, err_msg=name)
        scale = np.abs(target.astype(np.float64))
        if name == 'external_heat':
            scale = np.abs(expected['heat'][start:start + size].astype(np.float64)).sum(axis=1)
        error = np.abs(actual[finite].astype(np.float64) - target[finite])
        ratio = error / ((scale[finite] + 1) * (16 * np.finfo(np.float32).eps))
        assert np.all(ratio <= 1), (name, ratio.max(), np.argmax(ratio))
        worst = max(worst, ratio.max(initial=0))


@pytest.fixture
def launch(request, tmp_path, monkeypatch):
    if request.param == 'nki':
        return lambda kernel, args: kernel.simulate_batch(*args)
    from tests.support.compiled import fresh

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = fresh()

    def compiled(kernel, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                             simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        assert compiler.instruction_counts(folder)['TENSOR_REDUCE'] > 0
        for index, value in enumerate(outputs):
            artifact = folder / 'sg00' / f'output_{index}-birsim.npy'
            np.testing.assert_array_equal(value, np.load(artifact), strict=True)
        return outputs

    return compiled


@pytest.mark.parametrize('launch', [pytest.param('nki', marks=pytest.mark.simulator),
                                    pytest.param('trn2', marks=pytest.mark.compiled)], indirect=True)
@pytest.mark.parametrize(('mode', 'nenv'), [('adiabatic', 1), ('hot', 7), ('cold', 7), ('isolated', 7),
                                         ('threshold', 1), ('invalid', 7), ('dynamic', 7), ('tail', 129),
                                         ('cutoff', 1)])
def test_exchange(launch, mode, nenv):
    from neuron_sim.sph.transport.sph_surface_exchange import kernel as device

    case = _kernel_case(mode, nenv)
    kernel = device.build(count=case['mass'].shape[1], slots=max(1, case['pair'].shape[1]))
    previous = None
    for frame in range(4 if mode == 'dynamic' else 1):
        if frame == 1:
            case['pair'][-1, 0] = [0, 5]
        elif frame == 2:
            case['boundary'][-1, 3] = False
        elif frame == 3:
            case['ambient_temperature'][-1] = 375
        expected = sph_surface_exchange(**case)
        data = device.bind(**case)
        for start, args in zip(range(0, nenv, 128), kernel.batches(data), strict=True):
            outputs = launch(kernel, args)
            _compare(outputs, expected, case, start, min(128, nenv - start))
        if previous is not None:
            field = ('gradient', 'covered', 'external_heat')[frame - 1]
            assert np.any(expected[field][-1] != previous[field][-1])
        previous = expected
    if mode == 'hot':
        assert (expected['external_heat'] > 0).all()
    if mode == 'cold':
        assert (expected['external_heat'] < 0).all()
    if mode == 'threshold':
        assert not expected['isolated'][0, 4] and not expected['surface'][0, 4]
    if mode == 'cutoff':
        assert expected['isolated'][0, 0] and expected['covered'][0, 0]
        assert expected['isolated'][0, 5] and expected['exposed'][0, 5] and expected['heat'][0, 5] == 0


@pytest.mark.simulator
def test_nki_single_particle():
    from neuron_sim.sph.transport.sph_surface_exchange import kernel as device

    unit = np.ones((1, 1), np.float32)
    case = dict(pos=np.zeros((1, 1, 3), np.float32), mass=unit, density=unit, temperature=unit * 315,
                heat_capacity=unit * 10, valid=unit > 0, boundary=unit < 0, pair=np.empty((1, 0, 2), np.int32),
                pair_valid=np.empty((1, 0), bool), smoothing_length=1, ambient_temperature=300,
                convection_coefficient=2, emissivity=.25, dt=.1)
    actual = device.run(**case)
    expected = sph_surface_exchange(**case)
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        assert value.shape == expected[name].shape and value.dtype == expected[name].dtype
        if value.dtype == bool:
            np.testing.assert_array_equal(value, expected[name])
        else:
            limit = 16 * np.finfo(np.float32).eps * (np.abs(expected[name].astype(np.float64)) + 1)
            assert np.all(np.abs(value.astype(np.float64) - expected[name]) <= limit)
