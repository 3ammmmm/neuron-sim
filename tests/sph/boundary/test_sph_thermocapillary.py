"""Independent scalar replay and analytic two-layer thermocapillary checks.

Compare both device paths directly against the float32 reference.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.sph.boundary.sph_thermocapillary.reference import sph_thermocapillary
from tests.support import compiled

both = pytest.mark.parametrize('dtype', [np.float32, np.float64])


def scene(dtype, count=1):
    points = [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [4, 2, 1]]
    pos = np.tile(np.array(points, dtype), (count, 1, 1))
    mass = np.ones(pos.shape[:2], dtype)
    pair = np.tile(np.stack(np.triu_indices(len(points), 1), axis=-1), (count, 1, 1))
    return dict(pos=pos, vel=np.full_like(pos, 0.125), mass=mass, density=mass.copy(),
                material=np.tile(np.array([0, 0, 1, 1, 0], np.uint8), (count, 1)),
                temperature=pos[..., 1].copy(), smoothing_length=1.25, tension_slope=-0.5,
                dt=0.125, valid=mass.astype(bool), pair=pair, pair_valid=np.ones(pair.shape[:2], bool),
                gradient_threshold=0.01)


def replay(data):
    fields = ('pos', 'vel', 'mass', 'density', 'temperature')
    pos, vel, mass, density, temp = (data[key].astype(float) for key in fields)
    result = {key: np.zeros_like(pos) for key in
              ('gradient', 'normal', 'temperature_gradient', 'tangent', 'traction', 'force')}
    result.update(pos=pos.copy(), vel=vel.copy(), interface=np.zeros_like(mass, bool),
                  pair_force=np.zeros((*data['pair'].shape, 3)))
    radius = float(data['smoothing_length'])
    factor = (1890 / (64 * math.pi)) / (radius**4 * radius)
    for env, points in enumerate(pos):
        labels = data['material'][env].astype(int)
        slope = float(np.broadcast_to(data['tension_slope'], (len(pos),))[env])
        step = float(np.broadcast_to(data['dt'], (len(pos),))[env])
        volumes = {}
        for index, point in enumerate(points):
            if (data['valid'][env, index] and 0 < mass[env, index] < math.inf
                    and 0 < density[env, index] < math.inf and math.isfinite(temp[env, index])
                    and np.isfinite(point).all() and np.isfinite(vel[env, index]).all()):
                volumes[index] = mass[env, index] / density[env, index]
        rows = []
        for slot, ends in enumerate(data['pair'][env]):
            if not data['pair_valid'][env, slot] or any(index not in volumes for index in ends):
                continue
            for side, center in enumerate(ends):
                other = ends[1 - side]
                delta = [points[other, axis] - points[center, axis] for axis in range(3)]
                fraction = sum(value * value for value in delta) / (radius * radius)
                if not 0 < fraction < 1:
                    continue
                derivative = [factor * (1 - fraction) * (1 - fraction) * value for value in delta]
                for axis, component in enumerate(derivative):
                    weight = volumes[other] * component
                    result['gradient'][env, center, axis] += weight * (labels[other] - labels[center])
                    result['temperature_gradient'][env, center, axis] += weight * (temp[env, other] - temp[env, center])
                if labels[center] != labels[other]:
                    rows.append((slot, side, center, other, math.sqrt(sum(value**2 for value in derivative))))
        for index, gradient in enumerate(result['gradient'][env]):
            length = math.sqrt(sum(value**2 for value in gradient))
            if length <= data['gradient_threshold']:
                continue
            result['interface'][env, index] = True
            unit = [value / length for value in gradient]
            result['normal'][env, index] = unit
            thermal = result['temperature_gradient'][env, index]
            parallel = sum(unit[axis] * thermal[axis] for axis in range(3))
            for axis in range(3):
                tangent = thermal[axis] - parallel * unit[axis]
                result['tangent'][env, index, axis] = tangent
                if math.isfinite(slope):
                    result['traction'][env, index, axis] = tangent * slope
        for slot, side, center, other, magnitude in rows:
            if not all(result['interface'][env, index] for index in (center, other)):
                continue
            normal, stress = [(result[key][env, center] + result[key][env, other]) / 2
                              for key in ('normal', 'traction')]
            alignment = sum(value**2 for value in normal)
            parallel = sum(normal[axis] * stress[axis] for axis in range(3))
            area = volumes[center] * volumes[other] * magnitude
            for axis in range(3):
                value = area * (alignment * stress[axis] - parallel * normal[axis])
                signed = value if labels[center] == 0 else -value
                result['pair_force'][env, slot, side, axis] = signed
                result['force'][env, center, axis] += signed
        for index in volumes:
            for axis in range(3):
                key = (env, index, axis)
                result['vel'][key] += step * (result['force'][key] / mass[env, index])
                result['pos'][key] += step * result['vel'][key]
    return result


def check(data):
    expected = replay(data)
    actual = sph_thermocapillary(**data)
    assert actual.keys() == expected.keys()
    dtype = data['pos'].dtype
    limit = 16 * float(np.finfo(np.float32).eps)
    if dtype == np.float32:
        threshold = data['gradient_threshold']
        lengths = np.linalg.norm(expected['gradient'], axis=-1)
        near = np.count_nonzero(abs(lengths - threshold) < limit * (threshold + 1))
        assert near <= 0.01 * lengths.size
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape
        assert value.dtype == (bool if name == 'interface' else dtype)
        if value.dtype != np.float32:
            np.testing.assert_array_equal(value, target, err_msg=name)
        else:
            ratio = abs(value.astype(float) - target) / (limit * (abs(target) + 1))
            assert np.all(ratio <= 1), name
            np.testing.assert_array_equal(value[target == 0], 0)
    np.testing.assert_array_equal(actual['pair_force'][:, :, 0], -actual['pair_force'][:, :, 1])
    return actual


@both
@pytest.mark.parametrize('normal_change,along', [(0, 0), (2, 0), (0, 1), (0, -1), (2, 1)])
def test_plane(dtype, normal_change, along):
    data = scene(dtype)
    data['temperature'] = 300 + normal_change * data['pos'][..., 0] + along * data['pos'][..., 1]
    out = check(data)
    np.testing.assert_array_equal(out['normal'][0, :4], [[1, 0, 0]] * 4)
    np.testing.assert_array_equal(out['tangent'][..., [0, 2]], 0)
    np.testing.assert_array_equal(out['force'][..., [0, 2]], 0)
    kernel = (945 / (32 * math.pi * 1.25**5)) * (1 - 1 / 1.25**2)**2
    expected = -0.5 * along * kernel**2 * np.array([1, 1, -1, -1, 0])
    np.testing.assert_array_equal(np.sign(out['force'][0, :, 1]), np.sign(expected))
    assert np.all(abs(out['force'][0, :, 1] - expected) <= 16 * np.finfo(dtype).eps * (abs(expected) + 1))
    np.testing.assert_array_equal(out['force'].sum(axis=1), 0)
    np.testing.assert_array_equal(out['pos'][0, 4], [4.015625, 2.015625, 1.015625])


@both
def test_phase_and_slot_exchange(dtype):
    data = scene(dtype)
    first = check(data)
    data['pair'] = data['pair'][..., ::-1]
    reversed_slots = check(data)
    np.testing.assert_array_equal(reversed_slots['force'], first['force'])
    np.testing.assert_array_equal(reversed_slots['pair_force'], first['pair_force'][:, :, ::-1])
    data['material'] = 1 - data['material']
    swapped = check(data)
    np.testing.assert_array_equal(swapped['normal'], -first['normal'])
    np.testing.assert_array_equal(swapped['traction'], first['traction'])
    np.testing.assert_array_equal(swapped['force'], -first['force'])


@both
@pytest.mark.parametrize('count', [1, 7, 129])
def test_pair_replay(dtype, count):
    data = scene(dtype, count)
    rng = np.random.default_rng(37)
    data['pos'] += rng.uniform(-0.13, 0.13, data['pos'].shape).astype(dtype)
    data['smoothing_length'] = 1.875
    for name in ('mass', 'density', 'temperature', 'vel'):
        data[name] = rng.uniform(0.5, 1.5, data[name].shape).astype(dtype)
    data['dt'] = np.linspace(0.125, 0, count, dtype=dtype)
    data['tension_slope'] = np.linspace(-0.75, 0.5, count, dtype=dtype)
    data['pair'][:, -1] = [2, 0]
    data['pair_valid'][1::2, 1] = False
    data['pair'][1::2, 1] = [-1, 999]
    snapshot = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
    out = check(data)
    for key, value in snapshot.items():
        np.testing.assert_array_equal(data[key], value)
    assert np.any(out['force'])
    ends = np.where(data['pair_valid'][..., None], data['pair'], 0)
    mean = out['normal'][np.arange(count)[:, None, None], ends].mean(axis=2)
    for vectors, normals in [(out['tangent'], out['normal']), (out['pair_force'][:, :, 0], mean)]:
        products = vectors.astype(float) * normals
        assert np.all(abs(products.sum(-1)) <= 16 * np.finfo(dtype).eps * (abs(products).sum(-1) + 1))
    forces = out['force'].astype(float)
    assert np.all(abs(forces.sum(1)) <= 16 * np.finfo(dtype).eps * (abs(forces).sum(1) + 1))


def test_exact_threshold():
    data = scene(np.float64)
    data['smoothing_length'] = 2
    data['pair_valid'][0] = [True, True, False, False, False, True, False, True, False, False]
    data['gradient_threshold'] = (945 / (32 * math.pi)) / 32 * 0.75 * 0.75
    out = check(data)
    np.testing.assert_array_equal(out['gradient'][0, :4, 0], data['gradient_threshold'])
    assert not out['interface'].any()


@both
def test_inactive_coefficients(dtype):
    data = scene(dtype, 4)
    data['tension_slope'] = np.array([0, np.inf, np.nan, -1], dtype)
    out = check(data)
    assert np.all(out['interface'][:, :4]) and np.any(out['force'][3])
    np.testing.assert_array_equal(out['traction'][:3], 0)
    np.testing.assert_array_equal(out['vel'][:3], data['vel'][:3])


@both
@pytest.mark.parametrize('mode', ['weak', 'single', 'empty', 'one_sided', 'coincident', 'cutoff'])
def test_no_exchange(dtype, mode):
    data = scene(dtype)
    if mode == 'weak':
        data['gradient_threshold'] = 1
    elif mode == 'single':
        data['material'].fill(1)
    elif mode == 'empty':
        data['pair'] = data['pair'][:, :0]
        data['pair_valid'] = data['pair_valid'][:, :0]
    elif mode == 'one_sided':
        data['mass'][0, :2] = 0.001
    elif mode == 'coincident':
        data['pos'][0, 2:4] = data['pos'][0, :2]
        data['smoothing_length'] = 1
    else:
        data['smoothing_length'] = 1
    out = check(data)
    assert out['interface'].sum() == (2 if mode == 'one_sided' else 0)
    np.testing.assert_array_equal(out['force'], 0)
    np.testing.assert_array_equal(out['vel'], data['vel'])
    np.testing.assert_array_equal(out['pos'], data['pos'] + data['dt'] * data['vel'])


@pytest.mark.parametrize('field,bad', [('mass', 0), ('density', np.inf), ('temperature', np.nan), ('valid', False)])
def test_bad_particle(field, bad):
    data = scene(np.float64)
    data[field][0, 0] = bad
    with np.errstate(all='raise'):
        out = check(data)
    np.testing.assert_array_equal(out['pos'][0, 0], data['pos'][0, 0])
    np.testing.assert_array_equal(out['pair_force'][0, :4], 0)
    assert np.any(out['force'])


@pytest.mark.parametrize('field,bad', [('smoothing_length', 0), ('gradient_threshold', -1), ('dt', np.nan),
                                       ('material', 2), ('pair', [0, 0]), ('pair', [-1, 3])])
def test_invalid_input(field, bad):
    data = scene(np.float64)
    if field in ('pair', 'material'):
        data[field][0, 0] = bad
    else:
        data[field] = bad
    with pytest.raises(ValueError):
        sph_thermocapillary(**data)


LIMIT = 16 * np.finfo(np.float32).eps
cases = pytest.mark.parametrize('case', [
    'plane', 'reverse', 'phase', 'uniform', 'weak', 'mixed', 'tail', 'oblique', 'slots', 'single', 'normal', 'zero',
])


def _scene(case):
    nenv = {'plane': 1, 'tail': 129, 'mixed': 13}.get(case, 7)
    pos = np.tile(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], np.float32), (nenv, 1, 1))
    mass = np.ones(pos.shape[:2], np.float32)
    density = mass.copy()
    material = np.tile(np.array([0, 1, 0, 1], np.int32), (nenv, 1))
    temperature = pos[..., 0] * 0.75 + pos[..., 1]
    valid = np.ones_like(mass, bool)
    vel = np.full_like(pos, 0.125)
    pair = np.tile(np.array([[0, 1], [2, 3], [0, 2], [1, 3], [0, 3], [1, 2]], np.int32), (nenv, 1, 1))
    pair_valid = np.ones(pair.shape[:2], bool)
    slope = np.linspace(-0.5, -0.25, nenv, dtype=np.float32)
    dt = np.linspace(0.125, 0.25, nenv, dtype=np.float32)
    radius = 1.25
    if case == 'reverse':
        temperature[::2] *= -1
    elif case == 'phase':
        material[::2] = 1 - material[::2]
        material[1::2] = [0, 0, 1, 1]
    elif case == 'uniform':
        temperature.fill(9)
    elif case == 'weak':
        mass[1::2, 0] = 4
    elif case == 'mixed':
        mass[1, 0], density[2, 1], temperature[3, 2] = 0, np.inf, np.nan
        vel[4, 1, 2], pos[5, 2, 1] = -np.inf, np.nan
        slope[6:9] = [0, np.inf, np.nan]
        valid[9, 0], material[9, 0] = False, -13
        mass[10, 3], density[11, 2] = np.nan, -1
    elif case in ('tail', 'oblique'):
        rng = np.random.default_rng(137)
        pos += rng.uniform(-0.12, 0.12, pos.shape).astype(np.float32)
        density[:] = rng.uniform(0.8, 1.3, mass.shape)
        mass[:] = rng.uniform(0.6, 1.2, mass.shape)
        radius = 1.75
        pair[::2, 0] = [1, 0]
        pair_valid[1::3, 2] = False
        temperature[-1] *= -1
    elif case == 'slots':
        pair[::2, 4] = [1, 0]
        pair_valid[1::2, 0] = False
        pair[1::2, 0] = [-9, 999]
        pair_valid[2] = False
        pos[3, 2] = pos[3, 0]
    elif case == 'single':
        material.fill(1)
    elif case == 'normal':
        temperature = pos[..., 0].copy()
    elif case == 'zero':
        dt.fill(0)
    return dict(pos=pos, vel=vel, mass=mass, density=density, material=material, temperature=temperature,
                smoothing_length=radius, tension_slope=slope, dt=dt, valid=valid, pair=pair, pair_valid=pair_valid,
                gradient_threshold=1. if case == 'weak' else 0.01)


def _check(case, data, actual):
    reference = sph_thermocapillary(**data)
    assert actual.keys() == reference.keys()
    threshold = data['gradient_threshold']
    distance = np.abs(np.linalg.norm(reference['gradient'], axis=-1) - threshold)
    near = np.count_nonzero(distance < LIMIT * (1 + threshold))
    assert near <= 0.01 * distance.size
    np.testing.assert_array_equal(actual['interface'], reference['interface'])
    worst = (0., '', 0)
    for name, expected in reference.items():
        if name == 'interface':
            continue
        result = actual[name]
        assert result.shape == expected.shape and result.dtype == np.float32
        if not expected.size:
            np.testing.assert_array_equal(result, expected)
            continue
        finite = np.isfinite(expected)
        np.testing.assert_array_equal(result[~finite], expected[~finite])
        error = np.zeros_like(expected, np.float64)
        values = expected[finite].astype(np.float64)
        error[finite] = np.abs(result[finite] - values) / (LIMIT * (1 + np.abs(values)))
        index = np.unravel_index(error.argmax(), error.shape)
        assert error[index] <= 1, (name, index, result[index], expected[index], error[index])
        worst = max(worst, (float(error[index]), name, int(index[0])))
    for name in ('normal', 'tangent', 'traction'):
        np.testing.assert_array_equal(actual[name][~reference['interface']], 0)
    action = actual['pair_force']
    np.testing.assert_array_equal(action[:, :, 0], -action[:, :, 1])
    np.testing.assert_array_equal(action[~reference['pair_force'].any(axis=(2, 3))], 0)
    for name in ('pos', 'vel'):
        fixed = np.all(reference[name] == data[name], axis=-1)
        np.testing.assert_array_equal(actual[name][fixed], data[name][fixed])
    if case in ('weak', 'single', 'uniform'):
        for name in ('force', 'pair_force'):
            np.testing.assert_array_equal(actual[name], 0)
    if case == 'weak':
        assert not actual['interface'][0].any() and actual['interface'][1].sum() == 1
        assert actual['traction'][1, 1, 1] != 0
    if case in ('single', 'uniform'):
        np.testing.assert_array_equal(actual['traction'], 0)
    if case == 'mixed':
        np.testing.assert_array_equal(actual['traction'][6:9], 0)
        np.testing.assert_array_equal(actual['force'][6:9], 0)
    if case == 'plane':
        assert actual['temperature_gradient'][0, 0, 0] > 0
        assert actual['force'][0, 0, 1] < 0
        assert abs(actual['tangent'][0, 0, 0]) <= LIMIT


@pytest.mark.simulator
@cases
def test_nki(case):
    from neuron_sim.sph.boundary.sph_thermocapillary import kernel as device

    data = _scene(case)
    _check(case, data, device.run(**data))


@pytest.mark.simulator
def test_nki_empty_slots():
    from neuron_sim.sph.boundary.sph_thermocapillary import kernel as device

    data = _scene('plane')
    data['pair'] = data['pair'][:, :0]
    data['pair_valid'] = data['pair_valid'][:, :0]
    _check('empty', data, device.run(**data))


@pytest.mark.compiled
@cases
def test_trn2(case, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.boundary.sph_thermocapillary import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled.fresh()
    data = _scene(case)
    nenv, count = data['mass'].shape
    nslot = data['pair'].shape[1]
    kernel = device.build(nparticle=count, nslot=nslot)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    physical = SimpleNamespace(nenv=nenv, **data)
    for name in ('smoothing_length', 'gradient_threshold'):
        setattr(physical, name, np.full(nenv, data[name], np.float32))
    chunks = {name: [] for name in kernel.writes}
    for batch, args in enumerate(kernel.batches(physical)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, output in zip(kernel.writes, outputs, strict=True):
            shape = (count,) if name == 'interface' else (count, 3)
            if name == 'pair_force':
                shape = (nslot, 2, 3)
            chunks[name].append(output.reshape(128, *shape))
    _check(case, data, {name: np.concatenate(parts)[:nenv] for name, parts in chunks.items()})
