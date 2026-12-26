"""Compare both physical execution paths to the float32 reference step."""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.transport.sph_surface_evaporation.reference import sph_surface_evaporation
from neuron_sim.sph.transport.sph_surface_evaporation.reference import sph_surface_evaporation as reference
from neuron_sim.sph.transport.sph_surface_exchange.reference import sph_surface_exchange


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _state(dtype):
    return dict(vel=np.array([[[2, -4, 1]]], dtype), mass=[[4]], temperature=[[310]], valid=[[True]],
                area=[[2]], specific_heat=2, latent_heat=16, ambient_temperature=300,
                relative_humidity=0.5, evaporation_coefficient=0.25, dt=1, exposure=0.5,
                history=np.array([[[11, 12]]]))


@pytest.mark.parametrize('field,value', [('area', [[0]]), ('exposure', 0), ('dt', 0), ('relative_humidity', 1),
                                         ('evaporation_coefficient', 0), ('ambient_temperature', 320)])
def test_no_evaporation(dtype, field, value):
    state = _state(dtype)
    state[field] = value
    result = sph_surface_evaporation(**state)
    for name in ('mass', 'temperature', 'valid', 'vel', 'history'):
        assert_array_equal(result[name], state[name])
    for name in result.keys() - state.keys():
        assert_array_equal(result[name], 0)


def test_single_latent_debit(dtype):
    result = sph_surface_evaporation(**_state(dtype))
    assert_array_equal(result['requested_mass'], [[1.25]])
    assert_array_equal(result['mass'], [[2.75]])
    assert_array_equal(result['latent_out'], [[20]])
    assert_array_equal(result['temperature'], [[307.5]])
    assert_array_equal(result['sensible_out'], [[768.75]])
    assert_array_equal(result['momentum_out'], [[[2.5, -5, 1.25]]])
    assert_array_equal(result['history'], [[[11, 12]]])


def test_heat_limited(dtype):
    state = dict(_state(dtype), dt=8, latent_heat=64)
    result = sph_surface_evaporation(**state)
    assert_array_equal(result['requested_mass'], [[10]])
    assert_array_equal(result['evaporated_mass'], [[1.25]])
    assert_array_equal(result['latent_out'], [[80]])
    assert_array_equal(result['temperature'], [[300]])
    assert_array_equal(result['vel'], state['vel'])
    assert_array_equal(result['valid'], True)


def test_energy_closure(dtype):
    mass = np.array([[4, 4, 4, 0], [2, 2, 2, 0]], dtype)
    temp = np.full_like(mass, 310)
    heat = np.array([[2, 2, 2, 2], [4, 4, 4, 4]], dtype)
    vel = np.ones((*mass.shape, 3), dtype)
    result = sph_surface_evaporation(vel, mass, temp, np.ones_like(mass, bool),
                                      [[0.125, 8, 8, 1], [8, 0, 0.125, 1]], heat,
                                      [[16, 64, 16, 16], [16, 64, 16, 16]], [300, 302], 0, 1, 1,
                                      history=np.ones_like(mass))
    stored = (result['mass'] * heat * result['temperature']).sum(axis=1)
    assert_array_equal(stored + result['total_sensible_out'] + result['total_latent_out'],
                       (mass * heat * temp).sum(axis=1))
    assert_array_equal(result['total_latent_out'], [164, 48])
    assert_array_equal(result['history'], [[1, 1, 0, 0], [0, 1, 1, 0]])
    assert_array_equal(result['depleted'], [[False, False, True, False], [True, False, False, False]])


def test_depletion_and_replay(dtype):
    state = dict(_state(dtype), dt=8)
    result = sph_surface_evaporation(**state)
    assert_array_equal(result['total_mass_out'], [4])
    assert_array_equal(result['total_momentum_out'], [[8, -16, 4]])
    assert_array_equal(result['total_latent_out'], [64])
    assert_array_equal(result['total_sensible_out'], [2416])
    assert_array_equal(result['neighbors_dirty'], [True])
    assert_array_equal(result['depleted'], [[True]])
    assert_array_equal(state['history'], [[[11, 12]]])
    assert_array_equal(state['vel'], [[[2, -4, 1]]])
    for name in ('mass', 'temperature', 'vel', 'history', 'valid'):
        assert_array_equal(result[name], 0)
        state[name] = result[name]
    for value in sph_surface_evaporation(**state).values():
        assert_array_equal(value, 0)


def test_surface_area_from_exchange(dtype):
    pos = np.zeros((1, 4, 3), dtype)
    pos[0, :, 0] = [-1, 0, 1, 2]
    ones = np.ones((1, 4), dtype)
    surface = sph_surface_exchange(pos, ones, ones, 310 * ones, ones, ones, [[0, 0, 0, 1]],
                                   [[[0, 1], [1, 2], [2, 3]]], [[1, 1, 1]], 1.5, 300, 0, 0, 1)
    assert_array_equal(surface['exposed'], [[True, False, False, False]])
    result = sph_surface_evaporation(pos, ones, surface['temperature'], [[1, 1, 1, 0]], surface['area'],
                                      2, 16, 300, 0, 1, 1)
    assert_array_equal(result['evaporated_mass'], [[1, 0, 0, 0]])
    assert_array_equal(result['mass'], [[0, 1, 1, 0]])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_environment_budgets(dtype, nenv):
    env, slot = np.indices((nenv, 6))
    mass = (3 + (env + slot) % 4).astype(dtype)
    ambient = (270 + np.arange(nenv) % 37).astype(dtype)
    temp = ambient[:, None] + np.array([9, 13, 8, -2, 19, 5], dtype)
    vel = np.stack((slot - 2, env % 13 - slot, env % 5 + 1), axis=-1).astype(dtype)
    heat = (2 + slot % 3).astype(dtype)
    latent = np.broadcast_to(np.array([16, 256, 4, 8, 16, 32], dtype), mass.shape)
    area = np.broadcast_to(np.array([0.125, 8, 16, 1, 0, 1], dtype), mass.shape)
    fraction = (1 + env % 4) / 4
    humidity = np.arange(nenv) % 3 / 4
    rate = (2 + np.arange(nenv) % 4) / 4
    step = (2 + np.arange(nenv) % 5) / 2
    valid = slot != 5
    vel[~valid] = np.nan
    history = env * 10 + slot + 1
    result = sph_surface_evaporation(vel, mass, temp, valid, area, heat, latent, ambient, humidity, rate,
                                      step, exposure=fraction, history=history)
    reference = {name: np.zeros_like(mass, dtype=float) for name in
                 ('requested_mass', 'evaporated_mass', 'mass', 'temperature', 'latent_out', 'sensible_out')}
    initial_energy = np.zeros_like(mass, dtype=float)
    for row, col in zip(*np.nonzero(valid), strict=True):
        index = row, col
        stock, specific, cost, start = (float(field[index]) for field in (mass, heat, latent, temp))
        initial_energy[index] = stock * specific * start
        floor = float(ambient[row])
        drive = max(0, start - floor)
        demand = rate[row] * step[row] * (1 - humidity[row]) * fraction[index] * area[index] * drive
        energy = min(cost * demand, cost * stock, specific * stock * drive)
        removed = energy / cost
        final = (initial_energy[index] - energy) / (specific * stock)
        reference['requested_mass'][index] = demand
        reference['evaporated_mass'][index] = removed
        reference['mass'][index] = stock - removed
        reference['temperature'][index] = final if removed < stock else 0
        reference['latent_out'][index] = energy
        reference['sensible_out'][index] = removed * specific * final

    live = reference['mass'] > 0
    for name, expected in dict(valid=live, depleted=valid & ~live, neighbors_dirty=(valid & ~live).any(axis=1),
                               history=np.where(live, history, 0), vel=np.where(live[..., None], vel, 0)).items():
        assert_array_equal(result[name], expected, strict=True)
    reference['momentum_out'] = reference['evaporated_mass'][..., None] * np.where(valid[..., None], vel, 0)
    ratios = []

    def check(name, expected, scale):
        actual = result[name]
        assert actual.dtype == dtype and actual.shape == expected.shape
        if dtype == np.float64:
            assert_array_equal(actual, expected)
        else:
            ratio = abs(actual - expected) / (16 * np.finfo(np.float32).eps * (scale + 1))
            ratios.append(ratio.max())
            assert ratio.max() <= 1, name

    for name, expected in reference.items():
        check(name, expected, abs(expected))
    for name in ('mass_out', 'latent_out', 'sensible_out', 'momentum_out'):
        terms = reference['evaporated_mass' if name == 'mass_out' else name]
        check('total_' + name, terms.sum(axis=1), abs(terms).sum(axis=1))
    assert_array_equal(result['mass'].sum(axis=1) + result['total_mass_out'], np.where(valid, mass, 0).sum(axis=1))
    before = np.where(valid[..., None], vel, 0) * mass[..., None]
    after = result['vel'] * result['mass'][..., None]
    assert_array_equal(after.sum(axis=1) + result['total_momentum_out'], before.sum(axis=1))


@pytest.mark.parametrize('field,value', [('mass', [[-1]]), ('area', [[np.nan]]), ('latent_heat', 0),
                                         ('specific_heat', -1), ('relative_humidity', 1.1), ('dt', [1, 2]),
                                         ('exposure', -0.1), ('history', [0]), ('vel', [[[1, 2, 3]]])])
def test_invalid_input(field, value):
    state = _state(np.float64)
    state[field] = value
    with pytest.raises(ValueError):
        sph_surface_evaporation(**state)


def _case(case):
    if case in ('partial', 'heat', 'tie'):
        state = dict(vel=np.array([[[3, -2, 1]]], np.float32), mass=[[4]], temperature=[[310]],
                     valid=[[True]], area=[[2]], specific_heat=2, latent_heat=16, ambient_temperature=300,
                     relative_humidity=0.5, evaporation_coefficient=0.25, dt=1, exposure=0.5)
        if case == 'heat':
            state.update(dt=8, latent_heat=67)
        if case == 'tie':
            state.update(mass=[[2]], temperature=[[350]], specific_heat=3, latent_heat=150,
                         history=np.array([[123456789]], np.int64))
        return state

    nenv = {'off': 7, 'mixed': 129, 'cleanup': 5, 'large': 2049}[case]
    env, slot = np.indices((nenv, 8))
    ambient = (280 + np.arange(nenv) % 17).astype(np.float32)
    temp = ambient[:, None] + np.array([9, 3, 18, 7, -2, 4, 6, 12], np.float32)
    vel = np.stack((env % 11 - slot, 1 - slot, slot % 3 - env % 5), axis=-1).astype(np.float32)
    mass = (1.3 + (env + slot) % 7 / 3).astype(np.float32)
    area = np.broadcast_to([0.02, 8, 12, 0, 2, 5, 9, 1], mass.shape).copy()
    exposure = ((env + slot) % 5 + 1) / 5
    exposure[:, 5] = 0
    valid = slot != 6
    mass[:, 7] = 0
    mass[~valid] = np.nan
    vel[:, 6:] = [np.nan, np.inf, -np.inf]
    temp[:, 6:] = np.nan
    area[:, 6:] = np.inf
    heat = 2.1 + slot % 4
    latent = np.broadcast_to([17, 129, 3, 11, 8, 19, np.nan, 0], mass.shape)
    history = np.stack((env + 123456789, slot - env), axis=-1).astype(np.int64)
    humidity = np.arange(nenv) % 4 / 4
    rate = 0.7 + np.arange(nenv) % 3 / 10
    step = 0.5 + np.arange(nenv) % 7 / 9
    if case == 'off':
        humidity[:] = 1
        humidity[1:3] = 0
        rate[1] = 0
        step[2] = 0
    elif case == 'cleanup':
        valid[1] = False
        valid[2, 2] = False
        exposure[3] = 0
    else:
        valid[1::3, 2] = False
        humidity[3::7] = 1
    return dict(vel=vel, mass=mass, temperature=temp, valid=valid, area=area, specific_heat=heat,
                latent_heat=latent, ambient_temperature=ambient, relative_humidity=humidity,
                evaporation_coefficient=rate, dt=step, exposure=exposure, history=history)


def _compare(actual, expected):
    assert actual.keys() == expected.keys()
    worst = (0., '', ())
    idle = expected['evaporated_mass'] == 0
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype, name
        if name in ('vel', 'history') or target.dtype == np.bool_:
            np.testing.assert_array_equal(value, target, err_msg=name)
            continue
        assert np.isfinite(value).all() and np.isfinite(target).all()
        if not name.startswith('total_'):
            np.testing.assert_array_equal(value[idle], target[idle], err_msg=name)
        np.testing.assert_array_equal(value[target == 0], 0, err_msg=name)
        scale = np.abs(target.astype(np.float64))
        if name == 'total_momentum_out':
            scale = np.abs(expected['momentum_out'].astype(np.float64)).sum(axis=1)
        ratio = np.abs(value.astype(np.float64) - target) / ((1 + scale) * (16 * np.finfo(np.float32).eps))
        location = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        worst = max(worst, (float(ratio[location]), name, location))
    assert worst[0] <= 1, worst


def _compiled(state, folder, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.transport.sph_surface_evaporation import kernel as device
    from tests.support import compiled

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled.fresh()
    data = device._prepare(**state)
    kernel = device.build(data.mass.shape[1], history_width=data.history.shape[2])
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        art = folder / str(index)
        art.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(art), simulate_compiled=True)
        stats = compiler.instruction_counts(art)
        assert Path(neff).stat().st_size > 0 and stats['TENSOR_REDUCE'] > 0
        for name, output in zip(kernel.writes, outputs, strict=True):
            if name in ('valid', 'depleted', 'neighbors_dirty'):
                assert output.dtype == np.int32 and np.isin(output, [0, 1]).all()
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    return device._unpack(batches, data, state.get('history'))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['partial', 'heat', 'tie', 'off', 'cleanup', 'mixed'])
def test_step(level, case, tmp_path, monkeypatch):
    from neuron_sim.sph.transport.sph_surface_evaporation import kernel as device

    state = _case(case)
    expected = reference(**state)
    if level == 'nki':
        actual = device.sph_surface_evaporation(**state)
    else:
        actual = _compiled(state, tmp_path, monkeypatch)
    _compare(actual, expected)
    if case == 'partial':
        np.testing.assert_array_equal(actual['temperature'], [[307.5]])
        np.testing.assert_array_equal(actual['sensible_out'], [[768.75]])
    if case == 'cleanup':
        np.testing.assert_array_equal(actual['neighbors_dirty'], [True, False, False, False, True])


@pytest.mark.simulator
def test_replay_and_dynamic_exposure():
    from neuron_sim.sph.transport.sph_surface_evaporation import kernel as device

    state = _case('cleanup')
    first = device.sph_surface_evaporation(**state)
    for name in ('vel', 'mass', 'temperature', 'valid', 'history'):
        state[name] = first[name]
    state['exposure'][:] = 0
    state['exposure'][3, 2] = 1
    second = device.sph_surface_evaporation(**state)
    _compare(second, reference(**state))
    np.testing.assert_array_equal(second['neighbors_dirty'], [False, False, False, True, False])


@pytest.mark.simulator
def test_many_batches():
    from neuron_sim.sph.transport.sph_surface_evaporation import kernel as device

    state = _case('large')
    _compare(device.sph_surface_evaporation(**state), reference(**state))


@pytest.mark.simulator
@pytest.mark.parametrize('shape', [(0, 4), (3, 0)])
def test_empty(shape):
    from neuron_sim.sph.transport.sph_surface_evaporation import kernel as device

    state = dict(vel=np.empty((*shape, 3), np.float32), mass=np.empty(shape), temperature=np.empty(shape),
                 valid=np.empty(shape, bool), area=np.empty(shape), specific_heat=1, latent_heat=1,
                 ambient_temperature=300, relative_humidity=0, evaporation_coefficient=1, dt=1,
                 history=np.empty((*shape, 3), np.uint8))
    actual = device.sph_surface_evaporation(**state)
    for name, value in reference(**state).items():
        np.testing.assert_array_equal(actual[name], value, strict=True)
