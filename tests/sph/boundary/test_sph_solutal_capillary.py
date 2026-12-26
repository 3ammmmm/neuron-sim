"""Closed-form planar and bent interfaces and a scalar mass ledger.

Compare both NKI execution levels with the reference, including both endpoint ledgers.
"""

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.sph.boundary.sph_solutal_capillary.reference import sph_solutal_capillary
from neuron_sim.sph.boundary.sph_solutal_capillary.reference import sph_solutal_capillary as reference
from tests.support import compiled

both = pytest.mark.parametrize('dtype', [np.float32, np.float64])
derivative = 945 * 9 / (32 * math.pi * 2**5 * 16)


def check(actual, expected, *, scale=None, steps=1):
    reference = np.asarray(expected, float)
    size = np.abs(reference) if scale is None else scale
    bound = 16 * np.finfo(actual.dtype).eps * steps * (size + 1)
    ratio = np.abs(actual.astype(float) - reference) / bound
    assert np.all(ratio <= 1), ratio


def plane(dtype, count=1):
    pos = np.tile(np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]], dtype), (count, 1, 1))
    pair = np.tile([[0, 1], [2, 3], [0, 2], [1, 3]], (count, 1, 1))
    mass = np.ones(pos.shape[:2], dtype)
    return dict(pos=pos, vel=np.full_like(pos, 0.125), mass=mass, density=mass.copy(),
                material=pos[..., 0].astype(np.uint8), temperature=np.zeros_like(mass),
                concentration=0.25 + 0.5 * pos[..., 1], smoothing_length=2, diffusivity=0.25,
                tension=3, temperature_slope=-1, concentration_slope=2, dt=0.125,
                valid=mass.astype(bool), pair=pair, pair_valid=np.ones(pair.shape[:2], bool),
                gradient_threshold=0.01)


@both
@pytest.mark.parametrize('count', [1, 7, 129])
def test_linear_plane(dtype, count):
    data = plane(dtype, count)
    data['mass'][:] = [1, 2, 4, 8]
    data['density'][:] = data['mass']
    data['dt'] = np.arange(1, count + 1, dtype=dtype) / 256
    data['concentration_slope'] = np.linspace(-2, 2, count, dtype=dtype)
    data['temperature'][:] = [0, 0.25, 0, 0.25]
    data['concentration'][1::2] = 1 - data['concentration'][1::2]
    original = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    out = sph_solutal_capillary(**data)
    for key, value in original.items():
        np.testing.assert_array_equal(data[key], value)
    for key, value in out.items():
        assert value.dtype == (bool if key == 'interface' else dtype)
    assert out['interface'].all()
    if dtype == np.float32:
        margin = 16 * np.finfo(dtype).eps
        near = abs(derivative - data['gradient_threshold']) < margin * (1 + data['gradient_threshold'])
        points = int(near) * data['mass'].size
        assert points <= 0.01 * data['mass'].size
    check(out['gradient'], [derivative, 0, 0])
    check(out['normal'], [1, 0, 0])
    np.testing.assert_array_equal(out['curvature'], 0)
    slope = data['concentration_slope'].astype(float)
    jump = np.where(np.arange(count) % 2, -0.5, 0.5)
    along = np.array([0., 1., 0.])
    check(out['concentration_tangent'], derivative * jump[:, None, None] * along)
    check(out['temperature_tangent'], derivative * 0.25 * along)
    check(out['tension'], 3 - data['temperature'] + slope[:, None] * data['concentration'])
    traction = derivative * (jump * slope - 0.25)[:, None, None] * along
    check(out['traction'], traction)
    force = derivative * traction * np.array([1, 1, -1, -1])[None, :, None]
    check(out['force'], force)
    check(out['vel'], 0.125 + data['dt'][:, None, None] * force / data['mass'][..., None])
    np.testing.assert_array_equal(out['pair_force'][:, :2], 0)
    check(out['pair_force'][:, 2:, 0], force[:, :2])
    np.testing.assert_array_equal(out['pair_force'][:, :, 0], -out['pair_force'][:, :, 1])
    received = data['dt'].astype(float) * 0.25 * (45 / (64 * math.pi)) * jump
    exchange = received[:, None] * [1.5, -1.5, 6, -6]
    check(out['exchange'], exchange)
    check(out['concentration'], data['concentration'] + exchange / data['mass'])


@both
@pytest.mark.parametrize('mode', ['uniform', 'normal', 'cancel'])
def test_zero_tangential_stress(dtype, mode):
    data = plane(dtype)
    if mode == 'uniform':
        data['concentration'].fill(1)
    elif mode == 'normal':
        data['concentration'][:] = data['pos'][..., 0]
    else:
        data['temperature'][:] = 2 * data['concentration']
    out = sph_solutal_capillary(**data)
    assert out['interface'].all()
    if mode == 'cancel':
        check(out['concentration_tangent'], [0, derivative / 2, 0])
        np.testing.assert_array_equal(out['tension'], 3)
    else:
        np.testing.assert_array_equal(out['concentration_tangent'], 0)
    if mode == 'uniform':
        np.testing.assert_array_equal(out['pair_exchange'], 0)
    np.testing.assert_array_equal(out['traction'], 0)
    np.testing.assert_array_equal(out['pair_force'], 0)
    np.testing.assert_array_equal(out['vel'], data['vel'])


@both
@pytest.mark.parametrize('reverse', [False, True])
def test_bent_interface(dtype, reverse):
    data = plane(dtype)
    data['material'][:] = [0, 1, 1, 0]
    data['pair_valid'][:] = [True, False, True, False]
    data['pair'][0, 1] = [-1, 999]
    data['temperature'].fill(0.5)
    data['concentration'].fill(0.75)
    if reverse:
        data['pair'] = data['pair'][..., ::-1]
    out = sph_solutal_capillary(**data)
    diagonal = math.sqrt(0.5)
    normal = np.array([[diagonal, diagonal, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0]])
    check(out['normal'], normal)
    np.testing.assert_array_equal(out['interface'], [[True, True, True, False]])
    bend = derivative * (diagonal - 1)
    check(out['curvature'], bend * np.array([2, 1, 1, 0]))
    check(out['tension'], 4)
    np.testing.assert_array_equal(out['traction'], 0)
    forces = 4 * derivative * 1.5 * bend * (normal[0] + normal[1:3]) / 2
    expected = np.vstack((forces.sum(axis=0), -forces, np.zeros(3)))
    check(out['pair_force'][0, ::2, int(reverse)], forces)
    np.testing.assert_array_equal(out['pair_force'][0, 1::2], 0)
    check(out['force'], expected)
    check(out['vel'], 0.125 + expected / 8)


@both
def test_oblique_projection(dtype):
    data = plane(dtype)
    data['pos'][:] = [[0, 0, 0], [-0.75, 0.75, 0], [0.75, 0.75, 0], [0, 1.5, 0]]
    data['concentration'][:] = [0, 0.25, 0.5, 0.75]
    out = sph_solutal_capillary(**data)
    factor = 945 / (32 * math.pi * 32) * (1 - 1.125 / 4)**2
    tangent = 0.25 * factor * np.array([-0.75, 0.75, 0])
    check(out['normal'], [math.sqrt(0.5), math.sqrt(0.5), 0])
    check(out['concentration_tangent'], tangent)
    check(out['traction'], 2 * tangent)
    force = 2 * tangent * factor * math.sqrt(1.125)
    check(out['force'], [force, force, -force, -force])


@both
def test_coincident_interface_endpoints(dtype):
    data = plane(dtype)
    data['pos'][..., 1] = 0
    data['concentration'][:] = [0, 1, 0, 1]
    out = sph_solutal_capillary(**data)
    assert out['interface'].all()
    check(out['gradient'], [derivative, 0, 0])
    np.testing.assert_array_equal(out['pair_exchange'], 0)
    np.testing.assert_array_equal(out['concentration'], data['concentration'])
    np.testing.assert_array_equal(out['pair_force'], 0)


def ledger(data):
    mass = data['mass'][0].astype(float)
    field = data['concentration'][0].astype(float)
    density = data['density'][0].astype(float)
    requested = np.zeros((4, 4))
    for first, second in data['pair'][0]:
        donor, receiver = sorted((first, second), key=field.__getitem__, reverse=True)
        weight = mass[donor] * mass[receiver] * (1 / density[donor] + 1 / density[receiver]) / 2
        rate = data['dt'] * data['diffusivity'] * weight * 45 / (64 * math.pi)
        requested[donor, receiver] = rate * (field[donor] - field[receiver])
    transfers = np.zeros((4, 4))
    for donor, receiver in zip(*np.nonzero(requested), strict=True):
        give = mass[donor] * field[donor] / sum(requested[donor])
        take = mass[receiver] * (1 - field[receiver]) / sum(requested[:, receiver])
        transfers[donor, receiver] = requested[donor, receiver] * min(1, give, take)
    net = transfers.T - transfers
    return np.array([[net[first, second], net[second, first]] for first, second in data['pair'][0]])


@both
@pytest.mark.parametrize('values', [[1, 0, 0, 0], [0, 1, 1, 1], [1, 0.25, 0.5, 0]])
def test_shared_budget(dtype, values):
    data = plane(dtype)
    data['mass'][:] = [0.5, 2, 1, 4]
    data['density'][:] = [1, 1, 2, 2]
    data['concentration'][:] = values
    data['diffusivity'] = 1024
    initial_mass = data['mass'].astype(float) * data['concentration']
    for step in range(1, 6):
        expected = ledger(data)
        out = sph_solutal_capillary(**data)
        check(out['pair_exchange'][0], expected)
        np.testing.assert_array_equal(out['pair_exchange'][..., 0], -out['pair_exchange'][..., 1])
        net = np.bincount(data['pair'].ravel(), expected.ravel(), minlength=4)
        scale = np.bincount(data['pair'].ravel(), np.abs(expected).ravel(), minlength=4)
        check(out['exchange'], net, scale=scale)
        check(out['concentration'], data['concentration'] + net / data['mass'])
        assert np.all((out['concentration'] >= 0) & (out['concentration'] <= 1))
        current_mass = data['mass'].astype(float) * out['concentration']
        error = abs(current_mass.sum() - initial_mass.sum())
        bound = 16 * np.finfo(dtype).eps * step * (current_mass.sum() + initial_mass.sum() + 1)
        assert error <= bound
        data['concentration'] = out['concentration']


@both
@pytest.mark.parametrize('mode', ['single', 'threshold', 'empty', 'coincident', 'radius', 'invalid'])
def test_inactive_interface(dtype, mode):
    data = plane(dtype)
    if mode == 'single':
        data['material'].fill(1)
    elif mode == 'threshold':
        data['gradient_threshold'] = 1
    elif mode == 'empty':
        data['pair'] = data['pair'][:, :0]
        data['pair_valid'] = data['pair_valid'][:, :0]
    elif mode == 'coincident':
        data['pos'][:, 2:] = data['pos'][:, :2]
    elif mode == 'radius':
        data['smoothing_length'] = 1
    else:
        data['valid'][0, 2] = False
        data['pos'][0, 2] = np.nan
        data['concentration'][0, 2] = np.nan
        data['density'][0, 3] = 0
    with np.errstate(all='raise'):
        out = sph_solutal_capillary(**data)
    for key in ('interface', 'normal', 'curvature', 'traction', 'force', 'pair_force', 'exchange', 'pair_exchange'):
        np.testing.assert_array_equal(out[key], 0)
    for key in ('vel', 'concentration'):
        np.testing.assert_array_equal(out[key], data[key])


def _case(kind, nenv):
    def rows(values, dtype=np.float32):
        array = np.asarray(values, dtype)
        return np.broadcast_to(array, (nenv, *array.shape)).copy()

    data = dict(pos=rows([[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]]),
                vel=rows([[-0., .125, -.25]] * 4), mass=rows([1, 2, 1, 2]), density=rows([1, 2, 1, 2]),
                material=rows([0, 0, 1, 1], np.int32), temperature=rows([0, .25, 0, .25]),
                concentration=rows([.25, .75, .25, .75]), smoothing_length=2., diffusivity=.25,
                tension=3., temperature_slope=-1., concentration_slope=2., dt=.125, valid=rows([1] * 4, bool),
                pair=rows([[0, 1], [2, 3], [0, 2], [1, 3], [3, 0], [0, 1]], np.int32),
                pair_valid=rows([1, 1, 1, 1, 0, 0], bool), gradient_threshold=.01)
    if kind == 'uniform':
        data['material'].fill(1)
    elif kind == 'reverse':
        data['concentration'][1::2] = 1 - data['concentration'][1::2]
        data['temperature'].fill(0)
        data['pair'][2::3] = data['pair'][2::3, :, ::-1]
    elif kind == 'cancel':
        data['temperature'] = 2 * data['concentration']
    elif kind == 'shared':
        data['pair_valid'].fill(True)
        data['mass'][:] = [.5, 2, 1, 4]
        data['density'][:] = [1, 1, 2, 2]
        data['diffusivity'] = 1024.
        data['concentration'][::3] = [1, 0, 0, 0]
        data['concentration'][1::3] = [0, 1, 1, 1]
        data['concentration'][2::3] = [1, .25, .5, 0]
    elif kind == 'invalid':
        data['pos'][0, 0, 1] = np.nan
        data['vel'][1, 1, 2] = -np.inf
        data['mass'][2, 2] = 0
        data['density'][3, 3] = np.inf
        data['concentration'][4, 1] = np.nan
        data['temperature'][5, 0] = np.inf
        data['valid'][6, 3] = False
        data['material'][6, 3] = 99
        data['concentration'][6, 3] = -4
        data['pair'][:, -1] = [-1, 999]
    elif kind == 'boundary':
        data['pos'][0, 2:] = data['pos'][0, :2]
        data['pos'][1, 2:, 0] = 2
        data['pos'][2, :, 1] = 0
        data['pair_valid'][3] = False
        data['pos'][4, 2:, 0] = 1.95
        data['dt'] = np.linspace(.125, 0, nenv, dtype=np.float32)
    elif kind == 'dynamic':
        rng = np.random.default_rng(157)
        data['pos'] += rng.uniform(-.2, .2, data['pos'].shape).astype(np.float32)
        data['density'] *= rng.uniform(.75, 1.5, (nenv, 4)).astype(np.float32)
        data['temperature'] = rng.uniform(-1, 1, (nenv, 4)).astype(np.float32)
        data['concentration'] = rng.random((nenv, 4), dtype=np.float32)
        data['material'] = rng.integers(0, 2, (nenv, 4), dtype=np.int32)
        data['pair'] = np.stack([rng.permutation(4)[pairs] for pairs in data['pair']])
        data['pair_valid'] = rng.random((nenv, 6)) > .2
        data['pair'][~data['pair_valid']] = [-3, 256]
        for name in ('tension', 'temperature_slope', 'concentration_slope'):
            data[name] = rng.uniform(-2, 2, nenv).astype(np.float32)
        data['dt'] = np.linspace(0, .25, nenv, dtype=np.float32)
        data['smoothing_length'] = 1.875
    elif kind == 'empty':
        data['pair'] = data['pair'][:, :0]
        data['pair_valid'] = data['pair_valid'][:, :0]
    return data


def _compiled(data, folder, monkeypatch):
    from neuron_sim.sph.boundary.sph_solutal_capillary import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled.fresh()
    packed, count, slots = device._pack(**data)
    kernel = device.build(count, max(slots, 1))
    assert kernel.instructions['DMA'] == 31 and 0 < kernel.sbuf_peak <= CAPACITY
    batches = []
    for index, args in enumerate(kernel.batches(packed)):
        artifacts = folder / str(index)
        artifacts.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    return device._unpack(batches, packed.nenv, count, slots)


def _compare(data, actual, expected):
    assert actual.keys() == expected.keys()
    eps = 16 * np.finfo(np.float32).eps
    threshold = data['gradient_threshold']
    distance = np.abs(np.linalg.norm(expected['gradient'], axis=-1) - threshold)
    near = np.count_nonzero(distance < eps * (1 + threshold))
    assert near <= .01 * distance.size
    env, slot = np.nonzero(data['pair_valid'])
    scales = {}
    for name in ('force', 'exchange'):
        scales[name] = np.zeros_like(expected[name], dtype=float)
        np.add.at(scales[name], (env[:, None], data['pair'][env, slot]),
                  np.abs(expected['pair_' + name][env, slot].astype(float)))
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype
        if name == 'interface':
            np.testing.assert_array_equal(value, target)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        error = np.zeros_like(target, dtype=float)
        error[finite] = abs(value[finite].astype(float) - target[finite])
        scale = scales.get(name, np.abs(target.astype(float)))
        ratio = error / (eps * (1 + np.where(finite, scale, 0)))
        peak = ratio.max(initial=0.)
        assert peak <= 1, name
    for name, mask in [('vel', ~np.any(expected['force'], axis=-1) | (np.asarray(data['dt']).reshape(-1, 1) == 0)),
                       ('concentration', expected['exchange'] == 0)]:
        np.testing.assert_array_equal(actual[name][mask].view(np.uint32), expected[name][mask].view(np.uint32))
    for name in ('normal', 'concentration_tangent', 'temperature_tangent'):
        np.testing.assert_array_equal(actual[name][~expected['interface']].view(np.uint32), 0)
    for name in ('pair_force', 'pair_exchange'):
        pairs = actual[name]
        np.testing.assert_array_equal(pairs[:, :, 0], -pairs[:, :, 1])
        disabled = ~data['pair_valid']
        np.testing.assert_array_equal(pairs[disabled].view(np.uint32), expected[name][disabled].view(np.uint32))


@pytest.mark.simulator
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('kind', 'nenv'), [('uniform', 1), ('reverse', 7), ('cancel', 1), ('shared', 7),
                                          ('invalid', 7), ('boundary', 7), ('dynamic', 129), ('empty', 1)])
def test_capillary(kind, nenv, level, tmp_path, monkeypatch):
    import nki
    from neuron_sim.sph.boundary.sph_solutal_capillary import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    data = _case(kind, nenv)
    expected = reference(**data)
    if level == 'nki':
        with simulator_only(), patch.object(nki, 'simulate', wraps=nki.simulate) as launches:
            actual = device.sph_solutal_capillary(**data)
        assert launches.call_count == (nenv + 127) // 128
    else:
        actual = _compiled(data, tmp_path, monkeypatch)
    _compare(data, actual, expected)
    if kind in ('uniform', 'cancel'):
        np.testing.assert_array_equal(actual['force'], 0.)
    if kind == 'reverse':
        assert actual['force'][0, 0, 1] > 0 > actual['force'][1, 0, 1]


@pytest.mark.simulator
def test_nki_reject_invalid_inputs():
    from neuron_sim.sph.boundary.sph_solutal_capillary import kernel as device

    for name, value in [('dt', -1), ('diffusivity', np.inf), ('gradient_threshold', -1), ('smoothing_length', 0),
                        ('material', 2), ('concentration', 1.25), ('pair', [0, 0]), ('pair', [1, 4])]:
        data = _case('reverse', 1)
        if isinstance(data[name], np.ndarray):
            data[name][0, 0] = value
        else:
            data[name] = value
        for run in (reference, device.sph_solutal_capillary):
            with pytest.raises(ValueError):
                run(**data)


@pytest.mark.simulator
def test_nki_detect_reversed_traction(monkeypatch):
    from neuron_sim.sph.boundary.sph_solutal_capillary import kernel as device

    data = _case('reverse', 7)
    expected = reference(**data)
    original = device._geometry

    def reversed_kernel(cx, left, right):
        inside, kernel, laplace = original(cx, left, right)
        return inside, cx.binary('neg', kernel), laplace

    monkeypatch.setattr(device, '_geometry', reversed_kernel)
    actual = device.sph_solutal_capillary(**data)
    with pytest.raises(AssertionError, match='gradient'):
        _compare(data, actual, expected)
