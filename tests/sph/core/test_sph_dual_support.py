"""Independent directed all-pairs checks for local Poly6 kernels.

The same physical kernel rebuilds every directed and unordered slot.
"""

import math
from itertools import combinations, count
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.core.sph_dual_support.reference import sph_dual_support
from neuron_sim.sph.core.sph_dual_support.reference import sph_dual_support as reference
from tests.support import compiled


def _reference_scene(dtype, size=5, nenv=1):
    rng = np.random.default_rng(58)
    shape = (nenv, size)
    return dict(pos=rng.uniform(-.45, .45, (*shape, 3)).astype(dtype),
                vel=rng.uniform(-.5, .5, (*shape, 3)).astype(dtype),
                mass=rng.uniform(.5, 3, shape).astype(dtype), valid=np.ones(shape, bool),
                smoothing_length=rng.uniform(.55, 1.35, shape).astype(dtype),
                reference_density=rng.uniform(.25, 2, shape).astype(dtype),
                pressure_coefficient=rng.uniform(.3, 1, shape).astype(dtype),
                external_force=rng.uniform(-.3, .3, (*shape, 3)).astype(dtype),
                dt=np.linspace(.01, .03, nenv, dtype=dtype), eos='linear')


def _reference(data):
    pos = data['pos'].astype(float)
    vel = data['vel'].astype(float)
    mass = data['mass'].astype(float)
    nenv, size = mass.shape
    radius, rest, stiffness = (np.broadcast_to(np.asarray(data[key], float), mass.shape)
                               for key in ('smoothing_length', 'reference_density', 'pressure_coefficient'))
    applied = np.broadcast_to(data['external_force'], pos.shape)
    steps = np.broadcast_to(data['dt'], (nenv,))
    bad = data['valid'] & (~np.isfinite(mass) | (mass <= 0))
    active = data['valid'] & ~bad
    edges = list(combinations(range(size), 2))
    pair = np.tile(np.array(edges, np.int32).reshape(-1, 2), (nenv, 1, 1))
    enabled = np.zeros(pair.shape[:2], bool)
    neighbors = np.zeros((nenv, size, size), bool)
    weight = np.zeros(neighbors.shape)
    grad = np.zeros((*neighbors.shape, 3))
    density = np.zeros_like(mass)
    pressure = np.zeros_like(mass)
    directed = np.zeros_like(grad)
    pair_force = np.zeros((*pair.shape, 3))
    count = np.zeros(mass.shape, np.int32)
    near = 0
    for env in range(nenv):
        live = np.flatnonzero(active[env])
        for target in live:
            length = radius[env, target]
            norm = 315 / (64 * math.pi * length**9)
            for source in live:
                offset = pos[env, target] - pos[env, source]
                gap = length**2 - math.fsum(component**2 for component in offset)
                near += int(abs(gap) < 16 * np.finfo(np.float32).eps * (length**2 + 1))
                if gap > 0:
                    index = env, target, source
                    neighbors[index] = True
                    weight[index] = norm * gap**3
                    grad[index] = -6 * norm * gap**2 * offset
                    density[env, target] += mass[env, source] * weight[index]
            pressure[env, target] = stiffness[env, target] * (density[env, target] - rest[env, target])
        for target in live:
            for source in live:
                if target == source:
                    continue
                index = env, target, source
                for center in (target, source):
                    length = radius[env, center]
                    offset = pos[env, target] - pos[env, source]
                    gap = max(length**2 - np.dot(offset, offset), 0)
                    slope = 945 * gap**2 / (32 * math.pi * length**9)
                    directed[index] += slope * pressure[env, center] / density[env, center]**2 * offset
                directed[index] *= mass[env, target] * mass[env, source]
        for slot, (left, right) in enumerate(edges):
            if neighbors[env, left, right] or neighbors[env, right, left]:
                enabled[env, slot] = True
                count[env, [left, right]] += 1
                pair_force[env, slot] = directed[env, left, right], directed[env, right, left]
    if data['pos'].dtype == np.float32:
        assert 100 * near <= neighbors.size
    force = directed.sum(axis=2)
    total = force + np.where(active[..., None], applied, 0)
    for env, particle in zip(*np.nonzero(active), strict=True):
        vel[env, particle] += steps[env] * total[env, particle] / mass[env, particle]
        pos[env, particle] += steps[env] * vel[env, particle]
    return dict(neighbor_valid=neighbors, weight=weight, grad=grad, density=density, pressure=pressure,
                pair=pair, pair_valid=enabled, pair_force=pair_force, count=count, force=force,
                total_force=total, bad_mass=bad, vel=vel, pos=pos), abs(directed).sum(axis=2)


def _reference_check(data):
    expected, magnitude = _reference(data)
    actual = sph_dual_support(**data)
    dtype = data['pos'].dtype
    ratios = {}
    for key, target in expected.items():
        value = actual[key]
        assert value.shape == target.shape
        if target.dtype.kind != 'f':
            assert_array_equal(value, target, strict=True)
            continue
        assert value.dtype == dtype
        scale = abs(target)
        if key == 'force':
            scale = magnitude
        if key == 'total_force':
            scale = magnitude + abs(target - expected['force'])
        ratio = abs(value.astype(float) - target) / (16 * np.finfo(dtype).eps * (scale + 1))
        ratios[key] = ratio.max(initial=0)
        assert ratios[key] <= 1, (key, ratios[key])
    frozen = ~data['valid'] | expected['bad_mass'] | (np.asarray(data['dt']).reshape(-1, 1) == 0)
    for key in ('pos', 'vel'):
        assert_array_equal(actual[key][frozen], data[key][frozen])
    outside = ~expected['neighbor_valid']
    assert_array_equal(actual['weight'][outside], 0)
    assert_array_equal(actual['grad'][outside], 0)
    assert_array_equal(actual['pair_force'][~expected['pair_valid']], 0)
    assert_array_equal(actual['pair_force'][:, :, 0], -actual['pair_force'][:, :, 1])
    assert_array_equal(actual['force'][expected['count'] == 0], 0)
    inactive = ~data['valid'] | expected['bad_mass']
    for key in ('density', 'pressure', 'total_force'):
        assert_array_equal(actual[key][inactive], 0)
    return actual


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_cloud(dtype, nenv):
    data = _reference_scene(dtype, nenv=nenv)
    data['valid'][1::3, 1] = False
    _reference_check(data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reverse_only(dtype):
    data = _reference_scene(dtype, 2)
    data['pos'][0] = [[0, 0, 0], [.75, 0, 0]]
    data['smoothing_length'][0] = [.5, 1]
    data['mass'][0] = [1 / 64, 64]
    result = _reference_check(data)
    assert_array_equal(result['neighbor_valid'][0], [[True, False], [True, True]])
    assert result['pair_valid'][0, 0]
    assert result['force'][0, 0, 0] < 0
    assert_array_equal(result['count'], 1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_equal_length_full_support(dtype):
    data = _reference_scene(dtype)
    data.update(smoothing_length=2, reference_density=4, pressure_coefficient=.5)
    result = _reference_check(data)
    assert result['pair_valid'].all()
    assert_array_equal(result['count'], 4)
    assert_array_equal(result['grad'], -result['grad'].swapaxes(1, 2))
    assert np.all(result['pressure'] < 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_coincident(dtype):
    data = _reference_scene(dtype, 3)
    data['pos'].fill(0)
    data.update(external_force=0)
    result = _reference_check(data)
    assert_array_equal(result['grad'], 0)
    assert_array_equal(result['force'], 0)
    assert_array_equal(result['vel'], data['vel'])
    assert_array_equal(result['count'], 2)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_open_boundary(dtype):
    data = _reference_scene(dtype, 12)
    data['pos'].fill(0)
    data['pos'][0, :, 0] = 3 * np.arange(12)
    data['pos'][0, 1, 0] = 1
    data['smoothing_length'][0, :2] = [1, 1.25]
    result = _reference_check(data)
    assert not result['neighbor_valid'][0, 0, 1]
    assert result['pair_valid'].sum() == 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('size', [0, 1])
def test_no_pairs(dtype, size):
    result = _reference_check(_reference_scene(dtype, size))
    assert result['pair'].shape == (1, 0, 2)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mask_and_bad_mass(dtype):
    data = _reference_scene(dtype, 6, 2)
    data['valid'][:, 0] = False
    data['mass'][:, :4] = [np.nan, 0, -1, np.inf]
    data['smoothing_length'][:, :4] = np.nan
    data['dt'][0] = 0
    _reference_check(data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_permutation(dtype):
    data = _reference_scene(dtype)
    original = _reference_check(data)
    order = [4, 1, 0, 3, 2]
    for key in ('pos', 'vel', 'mass', 'smoothing_length', 'valid', 'reference_density',
                'pressure_coefficient', 'external_force'):
        data[key] = data[key][:, order]
    shuffled = _reference_check(data)
    assert_array_equal(shuffled['density'], original['density'][:, order])
    assert_array_equal(shuffled['neighbor_valid'], original['neighbor_valid'][:, order][:, :, order])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_changing_support_and_momentum(dtype):
    data = _reference_scene(dtype, 3)
    data['pos'][0] = [[0, 0, 0], [.625, 0, 0], [.625, .625, 0]]
    data.update(external_force=0, dt=dtype(.005))
    initial = data['mass'][..., None].astype(float) * data['vel']
    trajectory = dict(data, pos=data['pos'].astype(float), vel=data['vel'].astype(float))
    for step, (lengths, enabled) in enumerate([([.4, .4, .4], [False, False, False]),
                                              ([.4, .8, .4], [True, False, True]),
                                              ([.8, .4, .4], [True, False, False])], 1):
        data['smoothing_length'][0] = lengths
        result = _reference_check(data)
        reference, _ = _reference(trajectory)
        for key in ('pos', 'vel'):
            trajectory[key] = reference[key]
            limit = 16 * np.finfo(dtype).eps * (abs(reference[key]) + 1)
            ratio = abs(result[key] - reference[key]) / limit
            assert ratio.max() <= 1
        assert_array_equal(result['pair_valid'][0], enabled)
        current = data['mass'][..., None].astype(float) * result['vel']
        bound = 16 * np.finfo(dtype).eps * step * (1 + abs(initial).sum(axis=1) + abs(current).sum(axis=1))
        residual = abs(current.sum(axis=1) - initial.sum(axis=1)) / bound
        assert residual.max() <= 1
        data.update(pos=result['pos'], vel=result['vel'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('length', [0, -1, np.nan, np.inf])
def test_invalid_length(dtype, length):
    data = _reference_scene(dtype)
    data['smoothing_length'][0, 1] = length
    with pytest.raises(ValueError, match='lengths'):
        sph_dual_support(**data)


def _scene(kind, nenv):
    rng = np.random.default_rng(158)
    shape = (nenv, 4)
    pos = np.tile(np.array([[0, 0, 0], [.75, 0, 0], [.25, .5, 0], [0, -.25, .375]], np.float32), (nenv, 1, 1))
    mass = rng.uniform(.5, 2, shape).astype(np.float32)
    radius = rng.uniform(.55, 1.4, shape).astype(np.float32)
    valid = np.ones(shape, bool)
    dt = np.linspace(.01, .04, nenv, dtype=np.float32)
    applied = rng.uniform(-.3, .3, pos.shape).astype(np.float32)
    if kind in ('reverse', 'forward'):
        valid[:, 2:] = False
        radius[:, :2] = [.5, 1] if kind == 'reverse' else [1, .5]
        mass[:, :2] = [1 / 64, 64] if kind == 'reverse' else [2, 1]
    elif kind == 'equal':
        radius = 1.75
    elif kind == 'coincident':
        pos[:, 1] = pos[:, 0]
        dt[0] = 0
    elif kind == 'bad':
        mass[:4, 1] = [np.nan, -1, 0, np.inf]
        valid[4, 1] = False
        mass[4, 1] = -np.inf
        radius[:5, 1] = np.nan
        pos[:5, 1] = [np.nan, np.inf, -np.inf]
        applied[:5, 1] = np.nan
        valid[5] = False
    elif kind == 'tail':
        pos += rng.uniform(-.125, .125, pos.shape).astype(np.float32)
        valid[::3, 0] = False
        dt[1::9] = 0
    elif kind == 'boundary':
        pos[0, 1, 0] = radius[0, 0]
    return dict(pos=pos, vel=rng.uniform(-.5, .5, pos.shape).astype(np.float32), mass=mass, valid=valid,
                smoothing_length=radius, reference_density=np.array([.5, 1., 1.5, 2.], np.float32),
                pressure_coefficient=rng.uniform(.3, 1., (nenv, 1)).astype(np.float32), external_force=applied,
                dt=dt, eos='linear')


def _check(data, actual, expected):
    assert actual.keys() == expected.keys()
    sums = np.zeros_like(expected['force'], dtype=float)
    env, slot = np.nonzero(expected['pair_valid'])
    np.add.at(sums, (env[:, None], expected['pair'][env, slot]), abs(expected['pair_force'][env, slot]))
    scales = {'force': sums, 'total_force': sums + abs(expected['total_force'].astype(float) - expected['force'])}
    ratios = {}
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype, name
        if target.dtype != np.float32:
            np.testing.assert_array_equal(value, target, err_msg=name)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite], err_msg=name)
        scale = scales.get(name, abs(target.astype(float)))
        error = np.zeros(target.shape)
        error[finite] = abs(value[finite].astype(float) - target[finite])
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.where(finite, scale, 0)))
        ratios[name] = (ratio.max(initial=0.), np.unravel_index(ratio.argmax(), ratio.shape)[0] if ratio.size else 0)
        assert ratios[name][0] <= 1, (name, ratios[name])
    inactive = ~data['valid'] | expected['bad_mass']
    pos = np.where(inactive[..., None], 0, data['pos'])
    distance = ((pos[:, :, None] - pos[:, None, :]) ** 2).sum(axis=-1)
    square = np.asarray(data['smoothing_length'], np.float32)[..., None] ** 2
    near = abs(distance - square) < 16 * np.finfo(np.float32).eps * (1 + square)
    near &= ~inactive[:, :, None] & ~inactive[:, None, :]
    assert 100 * near.sum() <= near.size
    frozen = inactive | (data['dt'][:, None] == 0)
    for name in ('pos', 'vel'):
        np.testing.assert_array_equal(actual[name][frozen].view(np.uint32), data[name][frozen].view(np.uint32))
    for name in ('weight', 'grad'):
        np.testing.assert_array_equal(actual[name][~expected['neighbor_valid']], 0)
    for name in ('density', 'pressure', 'total_force'):
        np.testing.assert_array_equal(actual[name][inactive], 0)
    np.testing.assert_array_equal(actual['force'][expected['count'] == 0], 0)
    np.testing.assert_array_equal(actual['pair_force'][~expected['pair_valid']], 0)
    np.testing.assert_array_equal(actual['pair_force'][:, :, 0], -actual['pair_force'][:, :, 1])


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.sph.core.sph_dual_support import kernel as device

    leaf = device.build(count=4)
    assert 0 < leaf.sbuf_peak <= CAPACITY and leaf.instructions['DMA'] == 23
    assert leaf.reads == ('pos', 'vel', 'mass', 'smoothing_length', 'reference_density', 'pressure_coefficient',
                          'external_force', 'dt', 'valid')
    return leaf


@pytest.fixture(scope='module')
def compiler():
    return compiled.fresh()


def _execute(kernel, data, launch, expected):
    from neuron_sim.sph.core.sph_dual_support import kernel as device

    batches = [launch(*args) for args in kernel.batches(device.pack(**data))]
    actual = {}
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        target = expected[name]
        values = np.concatenate(parts)[:len(target)].reshape(target.shape)
        if target.dtype == bool:
            assert values.dtype == np.int32
            np.testing.assert_array_equal(values, target.astype(np.int32))
            values = values.astype(bool)
        actual[name] = values
    return actual


cases = pytest.mark.parametrize('kind,nenv', [('reverse', 1), ('forward', 7), ('equal', 7), ('mixed', 7),
                                              ('coincident', 7), ('bad', 7), ('tail', 129), ('boundary', 16)])


@pytest.mark.simulator
@cases
def test_nki(kernel, kind, nenv):
    from tests.support.kernel_contract_checks import simulator_only

    data = _scene(kind, nenv)
    expected = reference(**data)
    with simulator_only():
        actual = _execute(kernel, data, kernel.simulate_batch, expected)
    _check(data, actual, expected)


@pytest.mark.compiled
@cases
def test_trn2(kernel, compiler, kind, nenv, tmp_path, monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    data = _scene(kind, nenv)
    expected = reference(**data)
    batches = count()

    def launch(*args):
        folder = tmp_path / str(next(batches))
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    _check(data, _execute(kernel, data, launch, expected), expected)


@pytest.mark.simulator
@pytest.mark.parametrize('size', [1, 3])
def test_nki_public(size):
    from neuron_sim.sph.core.sph_dual_support import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    data = _scene('tail', 7)
    for name in ('pos', 'vel', 'mass', 'valid', 'smoothing_length', 'external_force'):
        data[name] = data[name][:, :size]
    data['reference_density'] = 1.
    with simulator_only():
        actual = device.sph_dual_support(**data, G=2)
    _check(data, actual, reference(**data))
