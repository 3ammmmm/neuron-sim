"""Identical raw fields through the simulator and the lowered trn2 program."""

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from neuron_sim.sph.transport.sph_heat_transport.reference import sph_heat_transport
from neuron_sim.sph.transport.sph_tensor_conduction.reference import sph_tensor_conduction
from neuron_sim.sph.transport.sph_tensor_conduction.reference import sph_tensor_conduction as reference


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_case(dtype):
    return dict(pos=np.array([[[0, 0, 0], [.5, 0, 0], [0, .25, 0]]], dtype),
                mass=np.array([[1, 2, 3]], dtype), density=np.array([[4, 5, 6]], dtype),
                temperature=np.array([[5, 9, -2]], dtype), heat_capacity=np.array([[2, 3, 4]], dtype),
                principal=np.array([[[1, 4, 0], [3, 2, 1], [2, 4, 6]]], dtype),
                rotation=np.tile(np.eye(3, dtype=dtype), (1, 3, 1, 1)), valid=np.ones((1, 3), bool),
                smoothing_length=1., dt=.025, pair=np.array([[[0, 1], [0, 2], [1, 2]]]),
                pair_valid=np.ones((1, 3), bool))


def _check(actual, expected, scale=None):
    assert actual.shape == expected.shape
    scale = np.abs(expected) if scale is None else scale
    error = np.abs(actual.astype(float) - expected)
    ratio = np.max(error / (16 * np.finfo(actual.dtype).eps * (1 + scale)), initial=0.)
    assert ratio <= 1


def _reference(data):
    pos = data['pos'].astype(float)
    mass, density, temp, capacity = (data[key].astype(float) for key in
                                     ('mass', 'density', 'temperature', 'heat_capacity'))
    radius = float(data['smoothing_length'])
    step = np.broadcast_to(data['dt'], (len(pos),)).astype(float)[:, None]
    tensor = np.zeros(data['rotation'].shape)
    for env, particle in zip(*np.nonzero(data['valid']), strict=True):
        axes = data['rotation'][env, particle].astype(float)
        for axis, value in zip(axes.T, data['principal'][env, particle], strict=True):
            tensor[env, particle] += float(value) * np.outer(axis, axis)
    mean = np.zeros(data['pair_valid'].shape)
    rates = np.zeros(data['pair'].shape)
    net = np.zeros_like(temp)
    terms = np.zeros_like(temp)
    for env, slot in zip(*np.nonzero(data['pair_valid']), strict=True):
        left, right = data['pair'][env, slot]
        delta = pos[env, right] - pos[env, left]
        distance = math.hypot(*delta)
        if not 0 < distance < radius:
            continue
        direction = delta / distance
        conductivities = [direction @ tensor[env, end] @ direction for end in (left, right)]
        if min(conductivities) <= 0:
            continue
        mean[env, slot] = 2 / sum(1 / value for value in conductivities)
        weight = 45 * (radius - distance) / (math.pi * radius**6)
        for end in (left, right):
            weight *= mass[env, end] / density[env, end]
        for side, (end, other) in enumerate(((left, right), (right, left))):
            rate = weight * mean[env, slot] * (temp[env, other] - temp[env, end])
            rates[env, slot, side] = rate
            net[env, end] += rate
            terms[env, end] += abs(rate)
    return (dict(tensor=tensor, pair_conductivity=mean, pair_heat_rate=rates, heat_rate=net,
                 heat=step * net, temperature=temp + step * net / capacity),
            dict(heat_rate=terms, heat=step * terms))


def _reference_compare(data):
    actual = sph_tensor_conduction(**data)
    expected, scales = _reference(data)
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        assert value.dtype == data['pos'].dtype
        _check(value, expected[key], scales.get(key))
    rates = actual['pair_heat_rate']
    np.testing.assert_array_equal(rates[..., 0], -rates[..., 1])
    change = (actual['temperature'].astype(float) - data['temperature']) * data['heat_capacity']
    energy_scale = (np.abs(data['temperature'].astype(float)) * data['heat_capacity'] + scales['heat']).sum(1)
    assert np.all(abs(change.sum(1)) <= 16 * np.finfo(rates.dtype).eps * (1 + energy_scale))
    return actual


@pytest.mark.parametrize('count', [1, 7, 129])
def test_mixed_neighbors(dtype, count):
    rng = np.random.default_rng(540)
    shape = (count, 6)
    pos = rng.uniform(-.65, .65, (*shape, 3)).astype(dtype)
    valid = rng.random(shape) > .1
    neighbors = sph_cell_neighbors(pos, valid, np.zeros(3), .7, 1.25, 15)
    frames, _ = np.linalg.qr(rng.normal(size=(*shape, 3, 3)))
    data = dict(pos=pos, valid=valid, rotation=frames.astype(dtype), pair=neighbors.pair,
                pair_valid=neighbors.pair_valid, smoothing_length=1.25,
                principal=rng.uniform(.1, 4, pos.shape).astype(dtype), dt=rng.uniform(0, .04, count).astype(dtype),
                mass=rng.uniform(.1, .8, shape).astype(dtype), density=rng.uniform(2, 6, shape).astype(dtype),
                heat_capacity=rng.uniform(1, 5, shape).astype(dtype),
                temperature=rng.uniform(-5, 5, shape).astype(dtype))
    result = _reference_compare(data)
    assert np.any(result['heat'][-1] != 0)


def test_swap_and_repeated_slots(dtype):
    data = _reference_case(dtype)
    data['pair'][0, 2] = [0, 1]
    forward = _reference_compare(data)
    data['pair'] = data['pair'][..., ::-1]
    reverse = _reference_compare(data)
    np.testing.assert_array_equal(reverse['pair_heat_rate'], forward['pair_heat_rate'][..., ::-1])
    for key in ('pair_conductivity', 'heat_rate', 'heat', 'temperature'):
        np.testing.assert_array_equal(reverse[key], forward[key])


def test_rotation_covariance(dtype):
    data = _reference_case(dtype)
    data['rotation'][0, 1] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    before = _reference_compare(data)
    transform = np.array([[.6, 0, -.8], [.8, 0, .6], [0, -1, 0]], dtype)
    data['pos'] = data['pos'] @ transform.T
    data['rotation'] = transform @ data['rotation']
    after = _reference_compare(data)
    for key, value in before.items():
        expected = transform @ value.astype(float) @ transform.T if key == 'tensor' else value.astype(float)
        _check(after[key], expected)


def test_isotropic_transport(dtype):
    data = _reference_case(dtype)
    data['rotation'][0, 0] = [[.6, -.8, 0], [.8, .6, 0], [0, 0, 1]]
    data['principal'][...] = np.array([2, 3, 5])[:, None]
    result = _reference_compare(data)
    data.pop('rotation')
    conductivity = data.pop('principal')[..., 0]
    scalar = sph_heat_transport(**data, conductivity=conductivity,
                                fixed=~data['valid'], boundary_heat_rate=np.zeros((1, 3)))
    for key in ('pair_heat_rate', 'heat_rate', 'temperature'):
        _check(result[key], scalar[key].astype(float))


def test_rotated_insulator(dtype):
    data = _reference_case(dtype)
    data['rotation'][0, 0] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    data['principal'][0, 1] = 0
    result = _reference_compare(data)
    np.testing.assert_array_equal(result['pair_conductivity'], [[0, 4, 0]])
    data['principal'][0, 1] = 3
    result = _reference_compare(data)
    np.testing.assert_array_equal(result['pair_heat_rate'][0, 0], 0)
    assert result['pair_heat_rate'][0, 1, 0] < 0


@pytest.mark.parametrize('mode', ['equal', 'empty', 'padding', 'no_particles', 'outside', 'zero_step'])
def test_no_change(dtype, mode):
    data = _reference_case(dtype)
    if mode == 'equal':
        data['temperature'].fill(7)
    elif mode == 'empty':
        data['pair'] = data['pair'][:, :0]
        data['pair_valid'] = data['pair_valid'][:, :0]
    elif mode in ('padding', 'no_particles'):
        data['pair'].fill(-99)
        data['pair_valid'].fill(False)
        if mode == 'no_particles':
            for key in ('pos', 'mass', 'density', 'temperature', 'heat_capacity', 'principal', 'rotation', 'valid'):
                data[key] = data[key][:, :0]
    elif mode == 'outside':
        data['pos'][0] = [[0, 0, 0], [0, 0, 0], [1, 0, 0]]
    else:
        data['dt'] = 0
    result = _reference_compare(data)
    assert result['temperature'].tobytes() == data['temperature'].tobytes()
    np.testing.assert_array_equal(result['heat'], 0)
    if mode != 'zero_step':
        assert result['pair_heat_rate'].tobytes() == np.zeros(data['pair'].shape, dtype).tobytes()


@pytest.mark.parametrize(('field', 'bad'), [
    ('principal', [-1, 2, 3]), ('principal', [1, np.nan, 2]), ('rotation', np.diag([-1, 1, 1])),
    ('rotation', np.ones((3, 3))), ('rotation', np.inf), ('valid', False), ('heat_capacity', 0),
    ('density', 0), ('mass', -1), ('temperature', np.nan), ('pos', np.inf),
])
def test_invalid_particle_is_local(dtype, field, bad):
    data = _reference_case(dtype)
    data[field][0, 0] = bad
    with np.errstate(all='raise'):
        result = sph_tensor_conduction(**data)
    np.testing.assert_array_equal(result['tensor'][0, 0], 0)
    np.testing.assert_array_equal(result['pair_heat_rate'][0, :2], 0)
    np.testing.assert_array_equal(result['pair_conductivity'][0, :2], 0)
    assert result['temperature'][0, 0].tobytes() == data['temperature'][0, 0].tobytes()
    assert result['heat'][0, 0] == 0
    assert result['heat'][0, 1] < 0 < result['heat'][0, 2]


@pytest.mark.parametrize(('field', 'bad'), [
    ('pair', [[[0, 0], [0, 2], [1, 2]]]), ('pair', [[[0, 3], [0, 2], [1, 2]]]),
    ('dt', -1), ('smoothing_length', 0), ('principal', [1, 2, 3]), ('rotation', np.eye(3)),
])
def test_invalid_layout_or_parameter(field, bad):
    data = _reference_case(np.float64)
    data[field] = bad
    with pytest.raises(ValueError):
        sph_tensor_conduction(**data)


def _kernel_case(kind, nenv):
    def repeat(values, dtype=np.float32):
        return np.repeat(np.array(values, dtype)[None], nenv, axis=0)

    data = dict(pos=repeat([[0, 0, 0], [.5, .25, 0], [0, .5, .25], [.25, -.25, .5]]),
                mass=repeat([1, 2, 1.5, 3]), density=repeat([4, 5, 6, 7]), temperature=repeat([3, 10, -2, 6]),
                principal=repeat([[1, 5, 2], [3, 2, 7], [4, 1, 6], [2, 3, 1]]),
                rotation=np.tile(np.eye(3, dtype=np.float32), (nenv, 4, 1, 1)),
                heat_capacity=repeat([2, 3, 4, 5]), smoothing_length=np.float32(1.25), dt=np.float32(.025),
                valid=repeat([1, 1, 1, 1], bool), pair=repeat([[0, 1], [2, 0], [1, 3], [0, 1], [3, 0]], np.int32),
                pair_valid=repeat([1, 1, 1, 1, 1], bool))
    if kind in ('rotated', 'dynamic'):
        data['rotation'][:, 0] = [[.6, -.8, 0], [.8, .6, 0], [0, 0, 1]]
        data['rotation'][:, 1] = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
    if kind == 'dynamic':
        rng = np.random.default_rng(154)
        data['pos'] += rng.uniform(-.08, .08, data['pos'].shape).astype(np.float32)
        data['principal'] *= rng.uniform(.5, 2, data['principal'].shape).astype(np.float32)
        data['dt'] = np.linspace(0, .1, nenv, dtype=np.float32)
        data['pair'] = np.stack([rng.permutation(4)[pairs] for pairs in data['pair']])
        data['pair_valid'][::3, 1] = False
        data['pair'][::3, 1] = [-1, 999]
        data['rotation'][1::2, 0] = np.eye(3)
    elif kind == 'insulated':
        data['pos'][:, 1] = [.5, 0, 0]
        data['principal'][:, 1, 0] = 0
        data['principal'][:, 3] = 0
    elif kind == 'boundary':
        data['pos'][:, 1:] = [[0, 0, 0], [1.25, 0, 0], [0, 0, 2]]
    elif kind == 'invalid':
        data['rotation'][0, 0, 0, 0] = -1
        data['rotation'][1, 1, 1, 2] = .01
        data['principal'][2, 2, 0] = -1
        data['valid'][3, 3] = False
        data['temperature'][4, 0] = np.nan
        data['density'][5, 1] = np.inf
        data['heat_capacity'][6, 3] = 0
    elif kind == 'empty':
        data['pair'] = data['pair'][:, :0]
        data['pair_valid'] = data['pair_valid'][:, :0]
    elif kind == 'isothermal':
        data['temperature'].fill(-0.)
    return data


def _compiled(data, folder, monkeypatch):
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.sph.transport.sph_tensor_conduction import kernel as device
    from tests.support import compiled

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled.fresh()
    packed, count, slots = device._pack(**data)
    kernel = device.build(count, max(1, slots))
    assert kernel.instructions['DMA'] == 18 and 0 < kernel.sbuf_peak <= CAPACITY
    batches = []
    for index, args in enumerate(kernel.batches(packed)):
        artifacts = folder / str(index)
        artifacts.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    tails = ((count, 3, 3), (slots,), (slots, 2), (count,), (count,), (count,))
    return {name: np.concatenate(parts)[:packed.nenv, 0, :tail[0]].reshape(packed.nenv, *tail)
            for name, parts, tail in zip(kernel.writes, zip(*batches, strict=True), tails, strict=True)}


def _kernel_compare(data, actual, expected):
    terms = np.zeros_like(expected['heat_rate'], dtype=float)
    env, slot = np.nonzero(data['pair_valid'])
    np.add.at(terms, (env[:, None], data['pair'][env, slot]), abs(expected['pair_heat_rate'][env, slot]))
    scales = dict(heat_rate=terms, heat=terms * np.broadcast_to(data['dt'], (len(terms),))[:, None])
    assert actual.keys() == expected.keys()
    for name, target in expected.items():
        value = actual[name]
        assert value.dtype == target.dtype == np.float32 and value.shape == target.shape
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        scale = scales.get(name, np.abs(target.astype(float)))
        error = abs(value[finite].astype(float) - target[finite])
        ratio = np.max(error / (16 * np.finfo(np.float32).eps * (1 + scale[finite])), initial=0.)
        assert ratio <= 1, name
        fixed = expected['heat'] == 0 if name == 'temperature' else target == 0
        np.testing.assert_array_equal(value[fixed].view(np.uint32), target[fixed].view(np.uint32), err_msg=name)
    rates = actual['pair_heat_rate']
    np.testing.assert_array_equal(rates[..., 0], -rates[..., 1])


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('kind', 'nenv'), [('rotated', 1), ('dynamic', 129), ('insulated', 7), ('boundary', 1),
                                          ('invalid', 7), ('empty', 7), ('isothermal', 1)])
def test_conduction(kind, nenv, level, tmp_path, monkeypatch):
    import nki

    from neuron_sim.sph.transport.sph_tensor_conduction import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    data = _kernel_case(kind, nenv)
    expected = reference(**data)
    if level == 'nki':
        with simulator_only(), patch.object(nki, 'simulate', wraps=nki.simulate) as launches:
            actual = device.sph_tensor_conduction(**data)
        assert launches.call_count == (nenv + 127) // 128
    else:
        actual = _compiled(data, tmp_path, monkeypatch)
    _kernel_compare(data, actual, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('ends', [[-1, 0], [2, 2], [0, 4]])
def test_bad_enabled_pair(ends):
    from neuron_sim.sph.transport.sph_tensor_conduction import kernel as device

    data = _kernel_case('rotated', 1)
    data['pair'][0, 0] = ends
    with pytest.raises(ValueError, match='distinct'):
        device.sph_tensor_conduction(**data)
