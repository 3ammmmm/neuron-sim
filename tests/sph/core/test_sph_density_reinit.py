"""Independent all-sample enumeration and analytic Shepard corrections.

Exercise the same snapshot cases on NKI and compiled trn2 instructions.
"""

from itertools import count as counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.sph.core.sph_density_reinit.reference import sph_density_reinit
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _cloud(dtype, nenv=1):
    rng = np.random.default_rng(3401)
    shape = (nenv, 7)
    pos = rng.uniform(-.5, .5, (*shape, 3)).astype(dtype)
    distance2 = np.sum((pos[:, :, None] - pos[:, None, :]) ** 2, axis=-1)
    weight = (315 / (64 * np.pi)) * np.maximum(1 - distance2, 0) ** 3
    return dict(mass=rng.uniform(.2, 3, shape).astype(dtype), density=rng.uniform(1, 5, shape).astype(dtype),
                kernel_weight=weight, valid=rng.random(shape) > .1, boundary=rng.random(shape) < .25,
                update_mask=rng.random(shape) > .3, reference_density=rng.uniform(1, 3, (nenv, 1)).astype(dtype),
                pressure_coefficient=rng.uniform(.2, 2, (7,)).astype(dtype), min_neighbors=2)


def _row(dtype):
    return dict(mass=np.array([[2, 3, 4, 1]], dtype), density=np.array([[1, 2, 4, 8]], dtype),
                kernel_weight=np.array([[[1, 2, 0, 0], [1, 1, 2, 0], [0, 3, 1, 1], [0, 0, 1, 1]]], dtype),
                valid=np.ones((1, 4), bool), boundary=np.zeros((1, 4), bool), update_mask=np.ones((1, 4), bool),
                reference_density=dtype(3), pressure_coefficient=dtype(2))


def _enumerate(mass, density, kernel_weight, valid, boundary, update_mask,
               reference_density, pressure_coefficient, min_neighbors=1):
    old = density.astype(float)
    mass = mass.astype(float)
    result = old.copy()
    numerator = np.zeros_like(old)
    denominator = np.zeros_like(old)
    pressure = np.zeros_like(old)
    count = np.zeros(old.shape, np.int32)
    updated = np.zeros(old.shape, bool)
    reference = np.broadcast_to(reference_density, old.shape)
    stiffness = np.broadcast_to(pressure_coefficient, old.shape)
    update = np.broadcast_to(update_mask, old.shape)
    for env in range(len(old)):
        sources = [index for index in range(old.shape[1]) if valid[env, index]
                   and 0 < old[env, index] < np.inf and 0 < mass[env, index] < np.inf]
        for center in sources:
            target = env, center
            if boundary[target]:
                continue
            for other in sources:
                weight = float(kernel_weight[env, center, other])
                if not 0 < weight < np.inf:
                    continue
                term = mass[env, other] * weight
                numerator[target] += term
                denominator[target] += term / old[env, other]
                count[target] += other != center
            if update[target] and count[target] >= min_neighbors and denominator[target] > 0:
                result[target] = numerator[target] / denominator[target]
                updated[target] = True
            pressure[target] = float(stiffness[target]) * (result[target] - float(reference[target]))
    return dict(numerator=numerator, denominator=denominator, neighbor_count=count,
                updated=updated, density=result, pressure=pressure)


def _reference_check(data):
    expected = _enumerate(**data)
    before = data['density'].copy()
    dtype = before.dtype
    with np.errstate(divide='raise', invalid='raise'):
        actual = sph_density_reinit(**data)
    np.testing.assert_array_equal(before, data['density'])
    frozen = ~expected['updated']
    assert actual['density'][frozen].tobytes() == before[frozen].tobytes()
    for key, ref in expected.items():
        value = actual[key]
        assert value.shape == ref.shape
        if key in ('updated', 'neighbor_count'):
            np.testing.assert_array_equal(value, ref, strict=True)
            continue
        assert value.dtype == dtype
        np.testing.assert_array_equal(value[~np.isfinite(ref)], ref[~np.isfinite(ref)])
        finite = np.isfinite(ref)
        error = np.abs(value[finite].astype(float) - ref[finite])
        ratio = error / (16 * np.finfo(dtype).eps * (1 + np.abs(ref[finite])))
        assert ratio.max(initial=0) <= 1, key
    return actual


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_all_samples(dtype, nenv):
    _reference_check(_cloud(dtype, nenv))


def test_uniform_incomplete_support(dtype):
    data = _row(dtype)
    data['density'].fill(4)
    data['kernel_weight'][0, 0] = [0, .125, 0, 0]
    data['kernel_weight'][0, 1] *= 8
    data['boundary'][0, 3] = True
    result = _reference_check(data)
    np.testing.assert_array_equal(result['density'], [[4, 4, 4, 4]])
    np.testing.assert_array_equal(result['pressure'], [[2, 2, 2, 0]])


def test_snapshot_chain(dtype):
    data = _row(dtype)
    data['density'].flags.writeable = False
    result = _reference_check(data)
    np.testing.assert_array_equal(result['density'], np.array([[8/5, 13/5.5, 14/5.625, 5/1.125]], dtype))


def test_wall_completes_support(dtype):
    data = _row(dtype)
    data['boundary'][0, 3] = True
    data['min_neighbors'] = 2
    result = _reference_check(data)
    np.testing.assert_array_equal(result['updated'], [[False, True, True, False]])
    assert result['density'][0, 2] == dtype(14 / 5.625)
    data['valid'][0, 3] = False
    assert not _reference_check(data)['updated'][0, 2]


def test_empty_and_self_only(dtype):
    data = _row(dtype)
    data['kernel_weight'][0, :2] = [[0, 0, 0, 0], [0, .75, 0, 0]]
    result = _reference_check(data)
    np.testing.assert_array_equal(result['denominator'][0, :2], [0, 1.125])
    np.testing.assert_array_equal(result['pressure'][0, :2], [-4, -2])


def test_zero_volume_despite_neighbor(dtype):
    data = _row(dtype)
    data['mass'][0, 1] = np.finfo(dtype).tiny
    data['density'][0, 1] = np.finfo(dtype).max
    data['boundary'][0, 1] = True
    data['kernel_weight'][0, 0, 0] = 0
    with np.errstate(under='ignore', divide='raise', invalid='raise'):
        result = sph_density_reinit(**data)
    assert result['neighbor_count'][0, 0] == 1
    assert result['denominator'][0, 0] == 0
    assert not result['updated'][0, 0]
    assert result['density'][0, 0] == 1 and result['pressure'][0, 0] == -4


def test_bad_samples_and_padding(dtype):
    data = _cloud(dtype, 7)
    data['mass'][:, :2] = [np.nan, -1]
    data['density'][:, 2:4] = [0, np.inf]
    data['valid'][:, 4] = False
    data['kernel_weight'][:, 5, :3] = [np.nan, np.inf, -1]
    data['kernel_weight'][:, 6, 5] = np.nan
    _reference_check(data)


def test_reference_two_frames(dtype):
    data = _row(dtype)
    data['update_mask'][0] = [True, False, True, False]
    first = _reference_check(data)
    data['density'] = first['density']
    data['kernel_weight'][0, 1, 3] = .75
    data['update_mask'] = ~data['update_mask']
    second = _reference_check(data)
    assert np.all(second['density'][0, 1::2] != first['density'][0, 1::2])


def test_particle_and_environment_permutation(dtype):
    data = _row(dtype)
    data['mass'] = np.vstack([data['mass'], data['mass'] * 2])
    for key in ('density', 'valid', 'boundary', 'kernel_weight'):
        data[key] = np.repeat(data[key], 2, axis=0)
    data['update_mask'] = np.array([[True], [False]])
    original = _reference_check(data)
    order = [2, 0, 3, 1]
    for key in ('mass', 'density', 'valid', 'boundary', 'kernel_weight'):
        data[key] = data[key][::-1, order]
    data['kernel_weight'] = data['kernel_weight'][:, :, order]
    data['update_mask'] = data['update_mask'][::-1]
    permuted = _reference_check(data)
    for key, value in original.items():
        np.testing.assert_array_equal(permuted[key], value[::-1, order])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    from neuron_sim.sph.core.sph_density_reinit import kernel as device

    if request.param == 'nki':
        return device.run
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    tools = compiled_support.namespace()
    runs = counter()

    def compiled(**fields):
        shape = fields['density'].shape
        nenv, count = shape
        kernel = device.build(count=count, min_neighbors=fields.pop('min_neighbors', 1))
        for name in ('reference_density', 'pressure_coefficient', 'update_mask'):
            fields[name] = np.broadcast_to(fields[name], shape)
        data = SimpleNamespace(nenv=nenv, **fields)
        batches = []
        for args in kernel.batches(data):
            folder = tmp_path / str(next(runs))
            folder.mkdir()
            neff, outputs = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
            for name, tile in zip(kernel.writes, outputs, strict=True):
                assert tile.shape == (128, 1, count, 1)
                assert tile.dtype == (np.int32 if name in ('neighbor_count', 'updated') else np.float32)
            batches.append(outputs)
        result = {name: np.concatenate(parts).reshape(-1, count)[:nenv]
                  for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True)}
        assert np.isin(result['updated'], [0, 1]).all()
        result['updated'] = result['updated'].astype(bool)
        return result

    return compiled


def _data(nenv=1):
    rng = np.random.default_rng(9134)
    shape = (nenv, 5)
    return dict(mass=rng.uniform(.25, 4, shape).astype('f'), density=rng.uniform(1, 6, shape).astype('f'),
                kernel_weight=rng.integers(0, 5, (*shape, 5)).astype('f'), valid=np.ones(shape, bool),
                boundary=np.zeros(shape, bool), update_mask=np.ones(shape, bool),
                reference_density=rng.uniform(1, 3, (nenv, 1)).astype('f'),
                pressure_coefficient=np.linspace(.5, 2, 5, dtype='f'))


def _check(launch, data, reference=None):
    before = data['density'].copy()
    expected = sph_density_reinit(**(data if reference is None else reference))
    actual = launch(**data)
    assert actual.keys() == expected.keys()
    assert not np.shares_memory(actual['density'], data['density'])
    assert data['density'].tobytes() == before.tobytes()
    frozen = ~expected['updated']
    assert actual['density'][frozen].tobytes() == before[frozen].tobytes()
    for name, target in expected.items():
        value = actual[name]
        assert value.dtype == target.dtype and value.shape == target.shape
        if name in ('updated', 'neighbor_count'):
            np.testing.assert_array_equal(value, target)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        ref = target[finite].astype(np.float64)
        ratio = np.abs(value[finite] - ref) / (16 * np.finfo(np.float32).eps * (np.abs(ref) + 1))
        assert ratio.max(initial=0) <= 1, name
    return actual, expected


def test_wall_and_frozen_samples(launch):
    data = _data()
    data['mass'][0] = [2, 3, 4, 1, 5]
    data['density'][0] = [1, 2, 4, 8, 3]
    data['kernel_weight'][0, 2] = [0, 3, 1, 1, 0]
    data['boundary'][0, 3] = True
    data['update_mask'][0, 1] = False
    data['min_neighbors'] = 2
    actual, _ = _check(launch, data)
    assert actual['updated'][0, 2] and actual['neighbor_count'][0, 2] == 2
    assert actual['numerator'][0, 2] == 14 and actual['denominator'][0, 2] == 5.625
    assert actual['pressure'][0, 3] == 0


def test_isolated_self_and_zero_volume(launch):
    data = _data()
    data['kernel_weight'][0, :3] = [[0, 0, 0, 0, 0], [0, 2, 0, 0, 0], [0, 0, 0, 1, 0]]
    data['boundary'][0, 3] = True
    data['mass'][0, 3] = np.finfo(np.float32).tiny
    data['density'][0, 3] = np.finfo(np.float32).max
    actual, _ = _check(launch, data)
    assert not actual['updated'][0, :3].any()
    np.testing.assert_array_equal(actual['neighbor_count'][0, :3], [0, 0, 1])


def test_invalid_samples(launch):
    data = _data(7)
    data['valid'][::2, 3] = False
    data['mass'][0] = [np.nan, np.inf, -2, 1, 1]
    data['density'][1] = [np.nan, -0., np.inf, -1, 2]
    data['kernel_weight'][2, 1] = [np.nan, np.inf, -1, -np.inf, 1]
    _check(launch, data)


def test_particle_permutation(launch):
    data = _data(7)
    data['boundary'][:, 0] = True
    data['update_mask'][:, 2] = False
    original, _ = _check(launch, data)
    order = [3, 2, 4, 0, 1]
    for name in ('mass', 'density', 'valid', 'boundary', 'update_mask'):
        data[name] = data[name][:, order]
    data['kernel_weight'] = data['kernel_weight'][:, order][:, :, order]
    data['pressure_coefficient'] = data['pressure_coefficient'][order]
    permuted, _ = _check(launch, data)
    for name in ('neighbor_count', 'updated'):
        np.testing.assert_array_equal(permuted[name], original[name][:, order])


def test_kernel_two_frames(launch):
    data = _data(7)
    data['update_mask'][:, ::2] = False
    first, ref = _check(launch, data)
    data['update_mask'] = ~data['update_mask']
    data['kernel_weight'] = data['kernel_weight'].swapaxes(1, 2)
    data['density'] = first['density']
    second, _ = _check(launch, data, dict(data, density=ref['density']))
    assert first['updated'].any() and second['updated'].any()
    assert not (first['updated'] & second['updated']).any()


def test_tail_129(launch):
    data = _data(129)
    data['update_mask'] = np.arange(129)[:, None] % 3 != 0
    data['valid'][1::4, 2] = False
    data['boundary'][::2, 4] = True
    data['min_neighbors'] = 2
    actual, _ = _check(launch, data)
    assert actual['updated'][-1].any() and not actual['updated'][0].any()
