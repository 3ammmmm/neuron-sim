"""Closed-form and scalar checks of moving cloth/particle heat exchange."""

import math

import numpy as np
import pytest

from neuron_sim.coupling.deformable.sph_cloth_heat.reference import sph_cloth_heat


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def scene(dtype, count=1):
    def batch(values):
        return np.repeat(np.array([values], dtype), count, axis=0)

    return dict(pos=batch([[0, 0, 0], [.5, .5, .25], [1, .25, -.5]]),
                temperature=batch([12, 34, 8]), heat_capacity=batch([2, 3, .5]), valid=np.ones((count, 3), bool),
                node_pos=batch([[0, 0, 0], [2, 0, 0], [0, 1, 0], [2, 1, 0]]),
                node_temperature=batch([28, 7, 42, 16]), node_heat_capacity=batch([3, 1, 2, 4]),
                fixed=np.zeros((count, 4), bool), triangles=np.array([[0, 1, 2], [2, 1, 3]]),
                sample_face=np.array([0, 1, 0]), barycentric=np.array([[1, 0, 0], [.5, .25, .25], [0, .5, .5]], dtype),
                resistance=batch(.75), smoothing_length=batch(2), dt=batch(.25))


def reference(data, bad=()):
    fields = {key: value.astype(float) if value.dtype.kind == 'f' else value for key, value in data.items()}
    particles, nodes = fields['temperature'], fields['node_temperature']
    count, size = particles.shape
    faces = fields['sample_face']
    area = np.zeros((count, len(faces)))
    samples = np.zeros((*area.shape, 3))
    weight = np.zeros((count, size, len(faces)))
    exchange = np.zeros((*weight.shape, 3))
    power, power_scale = np.zeros_like(weight), np.zeros_like(weight)
    heat, node_heat = np.zeros_like(particles), np.zeros_like(nodes)
    magnitude, node_magnitude = np.zeros_like(particles), np.zeros_like(nodes)
    updated, node_updated = particles.copy(), nodes.copy()
    failed = np.zeros(count, bool)
    for env in range(count):
        if env in bad:
            failed[env] = True
            continue
        links = []
        for sample, face in enumerate(faces):
            ids = fields['triangles'][face]
            first, second, third = fields['node_pos'][env, ids]
            left, right = second - first, third - first
            gram = (left @ left) * (right @ right) - (left @ right)**2
            area[env, sample] = math.sqrt(max(0, gram)) / (2 * list(faces).count(face))
            bary = fields['barycentric'][sample]
            center = first + bary[1] * left + bary[2] * right
            samples[env, sample] = center
            for particle in np.flatnonzero(fields['valid'][env]):
                radius = fields['smoothing_length'][env]
                delta = fields['pos'][env, particle] - center
                fraction = max(0., (radius**2 - delta @ delta) / radius**2)
                local = area[env, sample] * fraction**2
                weight[env, particle, sample] = local
                for corner, node in enumerate(ids):
                    value = local * bary[corner] / fields['resistance'][env]
                    if value > 0:
                        links.append((particle, node, sample, corner, value))
        for particle, node, sample, corner, value in links:
            total = math.fsum(link[-1] for link in links if link[0] == particle)
            share = fields['heat_capacity'][env, particle] * value / total
            if not fields['fixed'][env, node]:
                total = math.fsum(link[-1] for link in links if link[1] == node)
                other = fields['node_heat_capacity'][env, node] * value / total
                share = share * other / (share + other)
            relaxation = -math.expm1(-value * fields['dt'][env] / share)
            energy = (nodes[env, node] - particles[env, particle]) * share * relaxation
            exchange[env, particle, sample, corner] = energy
            if fields['dt'][env] > 0:
                watts = energy / fields['dt'][env]
                power[env, particle, sample] += watts
                power_scale[env, particle, sample] += abs(watts)
            heat[env, particle] += energy
            node_heat[env, node] -= energy
            magnitude[env, particle] += abs(energy)
            node_magnitude[env, node] += abs(energy)
        for particle in np.flatnonzero(fields['valid'][env]):
            updated[env, particle] += heat[env, particle] / fields['heat_capacity'][env, particle]
        for node in np.flatnonzero(~fields['fixed'][env]):
            node_updated[env, node] += node_heat[env, node] / fields['node_heat_capacity'][env, node]
    fixed_heat = np.where(fields['fixed'], node_heat, 0)
    expected = dict(sample_pos=samples, sample_area=area, weight=weight, corner_heat=exchange, heat=heat,
                    node_heat=node_heat, fixed_heat=fixed_heat, external_heat=-fixed_heat.sum(axis=1),
                    temperature=updated, node_temperature=node_updated, bad_env=failed, heat_rate=power)
    scales = dict(heat=magnitude, node_heat=node_magnitude, heat_rate=power_scale,
                  fixed_heat=np.where(fields['fixed'], node_magnitude, 0),
                  external_heat=np.abs(fixed_heat).sum(axis=1))
    return expected, scales


def check(data, bad=(), truth=None, steps=1):
    dtype = data['pos'].dtype
    expected, scales = reference(data if truth is None else truth, bad)
    with np.errstate(all='raise'):
        result = sph_cloth_heat(**data)
    assert result.keys() == expected.keys()
    assert result['bad_env'].dtype == bool
    np.testing.assert_array_equal(result['bad_env'], expected['bad_env'])
    bound = 16 * np.finfo(dtype).eps
    maximum = 0.
    for key, target in expected.items():
        if key == 'bad_env':
            continue
        actual = result[key]
        assert actual.dtype == dtype and actual.shape == target.shape
        finite = np.isfinite(target)
        np.testing.assert_array_equal(actual[~finite], target[~finite])
        if key in ('sample_area', 'weight', 'corner_heat', 'fixed_heat'):
            assert not np.any(actual[target == 0])
        scale = scales[key] * steps if key in scales else abs(target)
        limit = bound * (scale + (steps if key in scales else 1))
        ratio = abs(actual[finite].astype(float) - target[finite]) / limit[finite]
        peak = ratio.max(initial=0)
        assert peak <= 1, (key, peak)
        maximum = max(maximum, peak)
    fluid = result['heat'].astype(float).sum(axis=1)
    cloth = result['node_heat'].astype(float).sum(axis=1)
    throughput = np.abs(expected['corner_heat']).sum(axis=(1, 2, 3))
    ledger = abs(fluid + cloth) / (bound * (2 * throughput + 1))
    assert np.all(ledger <= 1)
    balance = np.zeros(len(data['pos']))
    terms = np.zeros_like(balance)
    for prefix, enabled in (('', data['valid']), ('node_', ~data['fixed'])):
        key = prefix + 'temperature'
        old, new = data[key], result[key]
        free = enabled & ~expected['bad_env'][:, None]
        still = ~free | (expected[prefix + 'heat'] == 0)
        assert old[still].tobytes() == new[still].tobytes()
        capacity = np.where(free, data[prefix + 'heat_capacity'], 0).astype(float)
        before = capacity * np.where(free, old, 0)
        after = capacity * np.where(free, new, 0)
        incoming = np.where(free, result[prefix + 'heat'], 0).astype(float)
        assert np.all(abs(after - before - incoming) <= bound * (abs(before) + abs(after) + abs(incoming) + 1))
        balance += (after - before).sum(axis=1)
        terms += (abs(before) + abs(after)).sum(axis=1)
    external = result['external_heat'].astype(float)
    residual = abs(balance - external) / (bound * (terms + abs(external) + 1))
    assert np.all(residual <= 1)
    return result


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('fixed', [False, True])
def test_two_capacities(dtype, reverse, fixed):
    data = scene(dtype)
    data['valid'][:, 1:] = False
    data['sample_face'] = np.array([0])
    data['barycentric'] = data['barycentric'][:1]
    data['fixed'][0, 0] = fixed
    if reverse:
        data['temperature'][0, 0], data['node_temperature'][0, 0] = 28, 12
    result = check(data)
    reduced = 2 if fixed else 6 / 5
    energy = (16 if not reverse else -16) * reduced * (1 - math.exp(-1 / (3 * reduced)))
    for key, value in [('heat', energy), ('node_heat', -energy), ('external_heat', energy if fixed else 0)]:
        assert abs(float(result[key].flat[0]) - value) <= 16 * np.finfo(dtype).eps * (abs(value) + 1)


@pytest.mark.parametrize('mode', ['equal', 'collapsed', 'outside', 'zero_dt', 'empty', 'disabled'])
def test_no_exchange(dtype, mode):
    data = scene(dtype)
    if mode == 'equal':
        data['temperature'][:] = data['node_temperature'][:] = 19
    elif mode == 'collapsed':
        data['node_pos'][:, :, 1] = 0
    elif mode == 'outside':
        data['pos'][:, :, 2] = [2, 3, 4]
    elif mode == 'zero_dt':
        data['dt'][:] = 0
    elif mode == 'empty':
        data['sample_face'] = data['sample_face'][:0]
        data['barycentric'] = data['barycentric'][:0]
    else:
        data['valid'][:] = False
        data['pos'][:] = np.inf
        data['temperature'][:] = np.nan
    result = check(data)
    for key in ('heat', 'node_heat', 'corner_heat', 'external_heat', 'heat_rate'):
        assert not np.any(result[key])


@pytest.mark.parametrize('hot_side', ['cloth', 'fluid'])
def test_shared_budget(dtype, hot_side):
    data = scene(dtype)
    data['temperature'][:] = 1 if hot_side == 'cloth' else 11
    data['node_temperature'][:] = 11 if hot_side == 'cloth' else 1
    data['dt'][:] = 2000
    result = check(data)
    for key in ('temperature', 'node_temperature'):
        assert np.all((result[key] > 1) & (result[key] < 11))


def test_three_frames(dtype):
    data = scene(dtype)
    truth = data.copy()
    for frame in range(3):
        data['node_pos'][0, 1, 0] += .25
        data['node_pos'][0, 3, 2] += .125
        data['pos'][0, 1, 2] = [0, 3, .25][frame]
        result = check(data, truth=truth, steps=frame + 1)
        expected, _ = reference(truth)
        for key in ('temperature', 'node_temperature'):
            data[key] = result[key]
            truth[key] = expected[key]


def test_mixed_batch(dtype):
    data = scene(dtype, 129)
    rng = np.random.default_rng(5050)
    data['dt'][:] = rng.uniform(.01, 1, 129)
    data['resistance'][:] = rng.uniform(.25, 2, 129)
    data['pos'][:] += rng.integers(-3, 4, data['pos'].shape) / 16
    data['node_pos'][:, 3, 2] = rng.integers(-4, 5, 129) / 8
    data['fixed'][::2, 1] = True
    data['node_heat_capacity'][::2, 1] = np.nan
    data['valid'][::3, 2] = False
    data['temperature'][::3, 2] = np.nan
    data['node_pos'][4, 3] = data['node_pos'][4, 1]
    data['heat_capacity'][1, 0] = 0
    data['node_pos'][62, 0, 0] = np.nan
    data['node_temperature'][63, 2] = np.inf
    data['resistance'][64] = -1
    data['node_heat_capacity'][127, 3] = 0
    data['dt'][12] = np.nan
    result = check(data, bad=[1, 12, 62, 63, 64, 127])
    assert result['sample_area'][4, 1] == 0 and result['sample_area'][4, 0] > 0
    assert result['external_heat'][128] != 0


@pytest.mark.parametrize('field', ['triangles', 'sample_face', 'barycentric'])
def test_invalid_topology(dtype, field):
    data = scene(dtype)
    data[field].flat[0] = -1
    with pytest.raises(ValueError, match=field):
        sph_cloth_heat(**data)
