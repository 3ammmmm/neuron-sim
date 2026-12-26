"""Both simulation levels exercise the same thermal networks and physical batches.

Analytic thermal network and deformed material-point checks.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.fem_rigid.fem_rigid_heat.reference import fem_rigid_heat as numpy_ref
from neuron_sim.coupling.fem_rigid.fem_rigid_heat.reference import fem_rigid_heat
from tests.support import compiled


def _kernel_case(mode, nenv):
    reference = np.vstack((np.zeros(3), np.eye(3))).astype(np.float32)
    index = np.arange(nenv)
    current = np.tile(reference, (nenv, 1, 1))
    current[:, 1, 0] += index / 64
    current[:, 2, 2] = (index % 5) / 4
    current += (index % 7)[:, None, None] / 8
    temperature = np.tile(np.array([2, 4, 6, 8], np.float32), (nenv, 1))
    temperature[:, 2] += index / 128
    bodies = np.tile(np.array([12, -2, 7], np.float32), (nenv, 1))
    bodies[:, 0] += index / 32
    data = dict(current=current, temperature=temperature, body_temperature=bodies,
                nodal_capacity=[2, 3, 4, 5], body_capacity=[3, 2, 1], body_fixed=[False, False, False],
                body_id=[0, 1], resistance=[.5, .75], area_fraction=[.375, .625],
                dt=(1 + index % 6).astype(np.float32) / 8, active=np.ones((nenv, 2), bool))
    faces = [0, 0]
    weights = [[.25, .5, .25], [.1, .3, .6]]
    if mode == 'single':
        faces, weights = [0], [[0, 0, 1]]
        data.update(body_id=[0], resistance=.5, area_fraction=1, active=True, dt=100.)
    elif mode == 'shared_body':
        faces = [0, 2]
        data.update(body_id=[2, 2], area_fraction=1)
    elif mode == 'thermostats':
        faces = [0, 0, 1]
        weights = [[0, 0, 1], [0, 0, 1], [0, 1, 0]]
        data.update(body_id=[1, 0, 2], body_fixed=[True, True, False], active=True,
                    resistance=.25, area_fraction=.5, dt=.75)
    elif mode == 'disabled':
        data['active'][:] = False
    elif mode == 'mixed':
        data['active'][:, 0] = index % 3 != 1
        data['active'][:, 1] = index % 4 != 3
        data['body_fixed'] = np.column_stack((index % 2 == 0, index % 5 == 2, index % 7 == 3))
        data['nodal_capacity'] = 1 + (index[:, None] + np.arange(4)) % 5
    elif mode == 'zero':
        current[::3, 1] = current[::3, 2]
        data['dt'][1::3] = 0
        data['area_fraction'] = np.broadcast_to(data['area_fraction'], (nenv, 2)).copy()
        data['area_fraction'][2::3] = 0
    elif mode == 'parallel':
        faces, weights = [0, 1], [[0, 0, 1], [1, 0, 0]]
        data.update(body_id=[0, 0], resistance=[.5, .25], area_fraction=1)
    elif mode == 'empty':
        faces, weights = np.empty(0, int), np.empty((0, 3), np.float32)
        data.update(body_id=np.empty(0, int), active=False, resistance=1, area_fraction=1)
    static = dict(reference=reference, tets=np.array([[2, 0, 3, 1]]), face_id=faces, weights=weights)
    return static, data


def _kernel_check(actual, expected, data):
    assert actual._fields == expected._fields
    worst = {}
    for name, value, ref in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == ref.shape and value.dtype == ref.dtype == np.float32
        assert np.isfinite(value).all() and np.isfinite(ref).all()
        target = ref.astype(np.float64)
        ratio = abs(value - target) / ((abs(target) + 1) * (16 * np.finfo(np.float32).eps))
        worst[name] = float(ratio.max(initial=0))
        assert worst[name] <= 1, (name, worst[name], np.unravel_index(ratio.argmax(), ratio.shape))
    fixed = np.broadcast_to(data['body_fixed'], actual.body_heat.shape)
    inactive = ~np.broadcast_to(data['active'], actual.area.shape) | (expected.area == 0)
    inactive |= np.broadcast_to(data['dt'], (len(actual.area),))[:, None] == 0
    np.testing.assert_array_equal(actual.contact_heat[inactive], 0)
    np.testing.assert_array_equal(actual.external_heat[~fixed], 0)
    for name, silent in [('temperature', expected.nodal_heat == 0),
                         ('body_temperature', fixed | (expected.body_heat == 0))]:
        np.testing.assert_array_equal(getattr(actual, name)[silent].view(np.uint32), data[name][silent].view(np.uint32))


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('mode', 'nenv'), [
    ('single', 1), ('shared_face', 7), ('shared_body', 7), ('thermostats', 1), ('parallel', 7),
    ('disabled', 7), ('zero', 7), ('mixed', 129), ('two_steps', 7), ('empty', 1),
])
def test_heat(level, mode, nenv, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.coupling.fem_rigid.fem_rigid_heat import kernel as fem

    static, data = _kernel_case(mode, nenv)
    kernel = fem.build(**static, nbody=data['body_temperature'].shape[1])
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    if level == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled.namespace()
    batches = 0

    def launch(*args):
        nonlocal batches
        batches += 1
        if level == 'nki':
            results = kernel.simulate_batch(*args)
        else:
            folder = tmp_path / str(batches)
            folder.mkdir()
            neff, results = compiler['compile_trn2'](
                kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            counts = compiler['instruction_counts'](folder)
            assert Path(neff).stat().st_size and counts
            if mode != 'empty':
                assert counts['TENSOR_TENSOR'] > 0
        assert all(value.dtype == np.float32 and value.shape[:2] == (128, 1) for value in results)
        return results

    expected = numpy_ref(**static, **data)
    actual = kernel.run(**data, launch=launch)
    _kernel_check(actual, expected, data)
    if mode == 'single':
        np.testing.assert_allclose(actual.contact_heat, 12., rtol=16 * np.finfo(np.float32).eps, atol=0)
    if mode == 'two_steps':
        data['current'][:, 1, 0] *= 2
        data.update(body_id=[2, 0], active=np.array([[False, True]] * nenv), body_fixed=[True, False, False])
        data.update(temperature=actual.temperature, body_temperature=actual.body_temperature)
        reference = dict(data, temperature=expected.temperature, body_temperature=expected.body_temperature)
        following = kernel.run(**data, launch=launch)
        _kernel_check(following, numpy_ref(**static, **reference), data)
        assert np.all(following.area > actual.area) and np.all(following.body_heat[:, 0] != 0)
    assert batches == (nenv + 127) // 128 + (mode == 'two_steps')


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_case(dtype, nenv=1):
    reference = np.vstack((np.zeros(3), np.eye(3))).astype(dtype)
    return dict(
        reference=reference, current=np.tile(reference, (nenv, 1, 1)), tets=np.array([[2, 0, 3, 1]]),
        temperature=np.tile(np.array([2, 4, 6, 8], dtype), (nenv, 1)), nodal_capacity=[2, 3, 4, 5],
        body_temperature=np.full((nenv, 1), 12, dtype), body_capacity=3,
        face_id=[0], weights=[[0, 0, 1]], body_id=[0], resistance=.5, dt=.75,
    )


def _reference_check(actual, expected, scale=None):
    expected = np.asarray(expected, np.float64)
    assert expected.shape == actual.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(np.float64) - expected) / bound
    assert np.max(ratio, initial=0) <= 1, ratio.max()


@pytest.mark.parametrize('duration', [1e-6, .75, 100])
def test_two_capacities(dtype, duration):
    data = _reference_case(dtype)
    data['dt'] = dtype(duration)
    result = fem_rigid_heat(**data)
    assert all(value.dtype == dtype for value in result)
    decay = np.exp(-float(data['dt']) * 5 / 6)
    heat = 12 * (1 - decay)
    _reference_check(result.contact_heat, [[heat]])
    _reference_check(result.nodal_heat, [[heat, 0, 0, 0]])
    _reference_check(result.body_heat, [[-heat]])
    _reference_check(result.temperature, [[8 - 6 * decay, 4, 6, 8]])
    _reference_check(result.body_temperature, [[8 + 4 * decay]])
    np.testing.assert_array_equal(result.external_heat, 0)
    np.testing.assert_array_equal(data['temperature'], [[2, 4, 6, 8]])
    np.testing.assert_array_equal(data['body_temperature'], [[12]])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_affine_patch(dtype, nenv):
    data = _reference_case(dtype, nenv)
    index = np.arange(nenv)
    stretch = (1 + index % 8 / 4).astype(dtype)
    current = data['current']
    current[:, 1] = [0, 3, 4]
    current[:, 2, :] = 0
    current[:, 2, 0] = stretch
    current += [1, -2, 3]
    data.update(weights=[[.25, .5, .25]], area_fraction=.5, resistance=2,
                dt=(1 + index % 5).astype(dtype) / 8, active=(index % 4 != 3)[:, None])
    data['temperature'] = current @ np.array([2, -1, 1], dtype)
    data['body_temperature'][:, 0] = index % 13
    result = fem_rigid_heat(**data)
    position = np.column_stack((1 + stretch / 4, np.full(nenv, -.5), np.full(nenv, 5)))
    surface = 2 * position[:, 0] + 5.5
    area = 1.25 * stretch.astype(float)
    _reference_check(result.position[:, 0], position)
    _reference_check(result.surface_temperature[:, 0], surface)
    _reference_check(result.area[:, 0], area)
    shape = np.array([.25, .5, .25, 0])
    inverse = 1 / 3 + np.sum(shape**2 / data['nodal_capacity'])
    decay = np.exp(-inverse * area / 2 * data['dt'])
    heat = (index % 13 - surface) * (1 - decay) / inverse
    heat[index % 4 == 3] = 0
    nodal = heat[:, None] * shape
    _reference_check(result.contact_heat[:, 0], heat)
    _reference_check(result.nodal_heat, nodal)
    _reference_check(result.temperature, data['temperature'] + nodal / data['nodal_capacity'])
    _reference_check(result.body_temperature[:, 0], index % 13 - heat / 3)
    np.testing.assert_array_equal(result.temperature[index % 4 == 3], data['temperature'][index % 4 == 3])


@pytest.mark.parametrize('shared_body', [False, True])
def test_three_reservoir_modes(dtype, shared_body):
    data = _reference_case(dtype)
    data.update(face_id=[0, 1], nodal_capacity=1, body_capacity=1, dt=.5)
    if shared_body:
        data.update(body_id=[0, 0], weights=[[0, 0, 1], [0, 1, 0]],
                    body_temperature=np.array([[5]], dtype), temperature=np.array([[1, 7, 6, 8]], dtype))
    else:
        data.update(body_id=[0, 1], weights=[[0, 0, 1], [1, 0, 0]],
                    body_temperature=np.array([[1, 7]], dtype), temperature=np.array([[5, 4, 6, 8]], dtype))
    result = fem_rigid_heat(**data)
    mean = 13 / 3
    center = mean + (5 - mean) * np.exp(-1.5)
    leaves = (13 - center) / 2 + np.array([-3, 3]) * np.exp(-.5)
    exchange = leaves - [1, 7]
    if shared_body:
        _reference_check(result.contact_heat, exchange[None])
        _reference_check(result.temperature, [[*leaves, 6, 8]])
        _reference_check(result.body_temperature, [[center]])
    else:
        _reference_check(result.contact_heat, -exchange[None])
        _reference_check(result.temperature, [[center, 4, 6, 8]])
        _reference_check(result.body_temperature, leaves[None])
    balance = result.nodal_heat.sum(axis=1) + result.body_heat.sum(axis=1)
    _reference_check(balance, [0], abs(exchange).sum() + abs(center - 5))
    np.testing.assert_array_equal(result.external_heat, 0)


def test_parallel_patches(dtype):
    data = _reference_case(dtype, 129)
    index = np.arange(129)
    fixed = index % 2 == 0
    data.update(face_id=[0, 1], weights=[[0, 0, 1], [1, 0, 0]], body_id=[0, 0],
                body_fixed=fixed[:, None], resistance=[.5, .25],
                active=np.column_stack((index % 3 != 0, index % 4 != 0)))
    data['body_temperature'][:, 0] = index % 9 - 2
    result = fem_rigid_heat(**data)
    inverse = np.where(fixed, .5, 5 / 6)
    conductance = data['active'] * [1., 2.]
    total = conductance.sum(axis=1)
    heat = (index % 9 - 4) * (1 - np.exp(-.75 * inverse * total)) / inverse
    _reference_check(result.contact_heat, conductance * (heat / np.maximum(total, 1))[:, None])
    _reference_check(result.nodal_heat[:, 0], heat)
    _reference_check(result.body_heat[:, 0], -heat)
    _reference_check(result.external_heat[:, 0], np.where(fixed, heat, 0))
    _reference_check(result.temperature[:, 0], 2 + heat / 2)
    _reference_check(result.body_temperature[:, 0], index % 9 - 2 - np.where(fixed, 0, heat / 3))
    np.testing.assert_array_equal(result.body_temperature[fixed], data['body_temperature'][fixed])
    np.testing.assert_array_equal(result.contact_heat[~data['active']], 0)


def test_separate_thermostats(dtype):
    data = _reference_case(dtype)
    data.update(face_id=[0, 0, 1], weights=[[0, 0, 1], [0, 0, 1], [0, 1, 0]],
                body_id=[1, 0, 2], body_fixed=[True, True, False],
                body_temperature=np.array([[0, 12, -1]], dtype))
    result = fem_rigid_heat(**data)
    total = 8 * (1 - np.exp(-.75))
    hot, cold = total / 2 + 4.5, total / 2 - 4.5
    free = -7.5 * (1 - np.exp(-.5))
    _reference_check(result.contact_heat, [[hot, cold, free]])
    _reference_check(result.nodal_heat, [[total, free, 0, 0]])
    _reference_check(result.body_heat, [[-cold, -hot, -free]])
    _reference_check(result.external_heat, [[cold, hot, 0]])
    _reference_check(result.temperature, [[2 + total / 2, 4 + free / 3, 6, 8]])
    np.testing.assert_array_equal(result.body_temperature[:, :2], [[0, 12]])
    _reference_check(result.body_temperature[:, 2], [-1 - free / 3])


@pytest.mark.parametrize('mode', ['empty', 'disabled', 'collapsed', 'zero_area', 'zero_time', 'equal'])
def test_no_exchange(dtype, mode):
    data = _reference_case(dtype, 129)
    if mode == 'empty':
        data.update(face_id=np.empty(0, int), body_id=np.empty(0, int), weights=np.empty((0, 3), dtype))
    elif mode == 'disabled':
        data['active'] = False
    elif mode == 'collapsed':
        data['current'][:, 1] = data['current'][:, 2]
    elif mode == 'zero_area':
        data['area_fraction'] = 0
    elif mode == 'zero_time':
        data['dt'] = 0
    else:
        data['weights'] = [[.1, .2, .7]]
        data['temperature'][:] = 293.125
        data['body_temperature'][:] = 293.125
    result = fem_rigid_heat(**data)
    assert result.contact_heat.shape == (129, len(data['face_id']))
    for value in (result.contact_heat, result.nodal_heat, result.body_heat, result.external_heat):
        np.testing.assert_array_equal(value, 0)
    np.testing.assert_array_equal(result.temperature, data['temperature'])
    np.testing.assert_array_equal(result.body_temperature, data['body_temperature'])


@pytest.mark.parametrize(('name', 'value', 'error'), [
    ('face_id', [-1], IndexError), ('body_id', [1], IndexError), ('weights', [[.5, .5, .5]], ValueError),
    ('resistance', 0, ValueError), ('body_capacity', np.inf, ValueError), ('active', 1, TypeError),
])
def test_invalid_record(dtype, name, value, error):
    data = _reference_case(dtype)
    data[name] = value
    with pytest.raises(error):
        fem_rigid_heat(**data)
