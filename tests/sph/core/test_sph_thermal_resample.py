"""Analytic fields and independent extensive balances for SPH resampling.

Compare complete physical batches and re-submit actual frame state.
"""

from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.sph.core.sph_thermal_resample.reference import sph_thermal_resample


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def cloud(dtype, environments=1, size=14):
    shape = environments, size
    valid = np.broadcast_to(np.arange(size) < 7, shape).copy()
    pos = np.zeros((*shape, 3), dtype)
    pos[:, 1:7] = np.vstack((np.eye(3), -np.eye(3)))
    ids = np.full(shape, -1, np.int64)
    ids[:, :7] = [40, 20, 30, 10, 50, 60, 70]
    pair = np.array([[0, 1], [2, 0], [0, 3], [4, 0], [0, 5], [6, 0], [-1, 999]])
    state = dict(pos=pos, vel=np.zeros_like(pos), mass=np.full(shape, 4, dtype),
                 temperature=np.full(shape, 300, dtype), smoothing_length=np.ones(shape, dtype),
                 particle_id=ids, valid=valid, next_id=np.full(environments, 100),
                 material_id=np.full(shape, 8), material_params=np.ones((*shape, 1), dtype),
                 heat_capacity=np.full(shape, 16, dtype), concentration=np.full((*shape, 2), 0.5, dtype),
                 pair=np.broadcast_to(pair, (environments, 7, 2)).copy(),
                 pair_valid=np.broadcast_to(np.arange(7) < 6, (environments, 7)).copy())
    for values in state.values():
        if values.dtype.kind == 'f':
            values[~valid] = np.nan
    return state


def reference_check(actual, expected, dtype):
    if dtype == np.float64:
        np.testing.assert_array_equal(actual, expected)
        return
    expected = np.asarray(expected, float)
    error = np.abs(np.asarray(actual, float) - expected)
    ratio = np.max(error / (16 * np.finfo(dtype).eps * (np.abs(expected) + 1)), initial=0)
    assert ratio <= 1


def totals(state):
    mask = state['valid']
    mass, capacity, temp = (np.where(mask, state[key], 0).astype(float)
                            for key in ('mass', 'heat_capacity', 'temperature'))
    fractions = np.where(mask[..., None], state['concentration'], 0).astype(float)
    return np.column_stack((mass.sum(1), capacity.sum(1), (capacity * temp).sum(1),
                            (mass[..., None] * fractions).sum(1)))


def apply(state, requests, statuses, count=2, mask=None):
    environments = len(state['valid'])
    requests = np.asarray(requests, np.int64)
    if requests.ndim < 3:
        requests = np.broadcast_to(requests.reshape(-1, 2), (environments, requests.size // 2, 2))
    if mask is None:
        mask = np.ones(requests.shape[:2], bool)
    snapshot = {name: values.copy() for name, values in state.items()}
    result = sph_thermal_resample(**state, request=requests, request_valid=mask, split_count=count)
    for name in snapshot:
        np.testing.assert_array_equal(state[name], snapshot[name])
    np.testing.assert_array_equal(result['status'], np.broadcast_to(statuses, mask.shape))
    dtype = state['pos'].dtype
    for key in ('temperature', 'mass', 'heat_capacity', 'concentration'):
        assert result[key].dtype == dtype
        np.testing.assert_array_equal(result[key][~result['valid']], 0)
    for key in ('particle_id', 'material_id'):
        np.testing.assert_array_equal(result[key][~result['valid']], -1)
    before = totals(state)
    error = np.abs(totals(result) - before)
    ratio = np.max(error / (16 * np.finfo(dtype).eps * (np.abs(before) + 1)), initial=0)
    assert ratio <= 1
    return result


@pytest.mark.parametrize('count', [2, 8])
def test_constant(dtype, count):
    state = cloud(dtype)
    state['concentration'][:, :7] = [0, 1]
    result = apply(state, [(40, -1)], [1], count)
    children = [0, *range(7, 6 + count)]
    np.testing.assert_array_equal(result['temperature'][0, children], 300)
    np.testing.assert_array_equal(result['concentration'][0, children], [[0, 1]] * count)
    np.testing.assert_array_equal(result['heat_capacity'][0, children], 16 / count)
    np.testing.assert_array_equal(result['mass'][0, children], 4 / count)
    np.testing.assert_array_equal(result['material_id'][0, children], 8)
    np.testing.assert_array_equal(result['particle_id'][0, children], [40, *range(100, 99 + count)])


def affine(points):
    return [300, 0.5, 0.5] + points @ np.array([[8, 0.25, 0], [-4, 0, 0.125], [2, -0.125, 0.25]])


@pytest.mark.parametrize('count', [2, 8])
def test_linear_old_neighborhood(dtype, count):
    state = cloud(dtype, size=5 + count)
    values = affine(state['pos'].astype(float))
    state['temperature'] = values[..., 0].astype(dtype)
    state['concentration'] = values[..., 1:].astype(dtype)
    result = apply(state, [(40, -1), (50, 20)], [1, 1], count)
    children = [0, 4, *range(7, 5 + count)]
    directions = list(product((-1, 1), repeat=3)) if count == 8 else [(-1, 0, 0), (1, 0, 0)]
    expected = affine(np.array(directions) / 4)
    reference_check(result['temperature'][0, children], expected[:, 0], dtype)
    reference_check(result['concentration'][0, children], expected[:, 1:], dtype)
    np.testing.assert_array_equal(result['particle_id'][0, 4], 100)
    np.testing.assert_array_equal(result['heat_capacity'][0, 4], 16 / count)
    np.testing.assert_array_equal(result['temperature'][0, 1], 300)


def test_asymmetric_extrema(dtype):
    state = cloud(dtype)
    state['smoothing_length'][0, 0] = 4
    state['temperature'][0, [1, 4]] = [312, 296]
    state['concentration'][0, [1, 4]] = [[1, 0.75], [0.375, 0.5]]
    result = apply(state, [(40, -1)], [1])
    np.testing.assert_array_equal(result['temperature'][0, [0, 7]], [296, 304])
    np.testing.assert_array_equal(result['concentration'][0, [0, 7]], [[0.375, 0.5], [0.625, 0.5]])


def test_unequal_capacity_merge(dtype):
    state = cloud(dtype)
    state['mass'][0, :2] = [1, 3]
    state['heat_capacity'][0, :2] = [9, 1]
    state['temperature'][0, :2] = [400, 200]
    state['concentration'][0, :2] = [[1, 0], [0, 1]]
    result = apply(state, [(40, 20)], [1])
    assert not result['valid'][0, 0]
    assert result['particle_id'][0, 1] == 20
    assert result['material_id'][0, 1] == 8
    assert result['heat_capacity'][0, 1] == 10
    assert result['temperature'][0, 1] == 380
    np.testing.assert_array_equal(result['concentration'][0, 1], [0.25, 0.75])


def test_exclusive_claims(dtype):
    state = cloud(dtype)
    state['material_id'][0, 6] = 9
    state['temperature'][0, :7] += np.arange(7)
    state['heat_capacity'][0, :7] += np.arange(7)
    state['concentration'][0, :7, 0] = np.arange(7) / 8
    requests = [(40, -1), (20, 40), (30, 20), (20, 30), (70, 60), (100, -1), (20, -1), (1, 2)]
    result = apply(state, requests, [1, 4, 1, 4, 3, 2, 4, 0], mask=np.array([[True] * 7 + [False]]))
    np.testing.assert_array_equal(result['particle_id'][0, :7], [40, 20, 100, 10, 50, 60, 70])
    for key in ('temperature', 'heat_capacity', 'concentration', 'material_id', 'mass'):
        np.testing.assert_array_equal(result[key][0, 3:7], state[key][0, 3:7])
    assert result['next_id'][0] == 101


def test_multiple_parents(dtype):
    state = cloud(dtype, size=9)
    state['heat_capacity'][0, 3] = 2
    state['temperature'][0, 3] = 600
    state['material_id'][0, 3] = 99
    state['concentration'][0, 3] = [1, 0]
    result = apply(state, [(40, -1), (10, -1), (10, -1)], [1, 1, 4])
    np.testing.assert_array_equal(result['heat_capacity'][0, 7:], [1, 8])
    np.testing.assert_array_equal(result['temperature'][0, 7:], [600, 300])
    np.testing.assert_array_equal(result['material_id'][0, 7:], [99, 8])
    np.testing.assert_array_equal(result['concentration'][0, 7:], [[1, 0], [0.5, 0.5]])


@pytest.mark.parametrize('edges', [0, 4])
def test_deficient_neighborhood(dtype, edges):
    state = cloud(dtype)
    state['temperature'][0, [1, 4]] = [400, 200]
    state['pair'][0, :5] = [[0, 1], [4, 0], [2, 0], [0, 5], [0, 7]]
    state['pair_valid'][0] = False
    state['pair_valid'][0, :edges] = True
    state['pair_valid'][0, 4] = True
    result = apply(state, [(40, -1)], [1])
    np.testing.assert_array_equal(result['temperature'][0, [0, 7]], 300)


def test_round_trip(dtype):
    state = cloud(dtype)
    state['temperature'][0, [1, 4]] = [340, 260]
    state['concentration'][0, [1, 4]] = [[1, 0], [0, 1]]
    split = apply(state, [(40, -1)], [1])
    np.testing.assert_array_equal(split['temperature'][0, [0, 7]], [290, 310])
    second = {name: split.get(name, values) for name, values in state.items()}
    second['pair_valid'] = np.zeros_like(state['pair_valid'])
    merged = apply(second, [(100, 40)], [1])
    for key in ('temperature', 'heat_capacity', 'concentration', 'mass', 'particle_id', 'material_id'):
        np.testing.assert_array_equal(merged[key][0, :7], state[key][0, :7])
    assert merged['next_id'][0] == 101


@pytest.mark.parametrize('environments,size', [(0, 7), (1, 0), (1, 7)])
def test_empty_batch(dtype, environments, size):
    state = cloud(dtype, environments)
    for key in state.keys() - {'next_id'}:
        state[key] = state[key][:, :size]
    result = apply(state, [], [])
    for key in ('mass', 'temperature', 'heat_capacity', 'concentration', 'valid'):
        np.testing.assert_array_equal(result[key], state[key])


def test_no_space(dtype):
    state = cloud(dtype, size=7)
    result = apply(state, [(40, -1)], [5])
    assert result['overflow'][0] and not result['neighbors_dirty'][0]
    for key in state.keys() - {'pair', 'pair_valid'}:
        np.testing.assert_array_equal(result[key], state[key])


def test_129_environments(dtype):
    state = cloud(dtype, 129)
    rng = np.random.default_rng(49)
    for key in ('mass', 'heat_capacity', 'temperature', 'concentration'):
        values = state[key][:, :7]
        values[:] = rng.uniform(0.01, 1 if key == 'concentration' else 50, values.shape)
    requests = np.tile([[30, 20], [40, -1]], (129, 1, 1))
    requests[::2, 0] = [20, 30]
    result = apply(state, requests, [1, 1])
    mass, capacity, temp = (state[key][:, 1:3].astype(float) for key in ('mass', 'heat_capacity', 'temperature'))
    fractions = state['concentration'][:, 1:3].astype(float)
    reference_check(result['temperature'][:, 1], (capacity * temp).sum(1) / capacity.sum(1), dtype)
    reference_check(result['heat_capacity'][:, 1], capacity.sum(1), dtype)
    reference_check(result['mass'][:, 1], mass.sum(1), dtype)
    reference_check(result['concentration'][:, 1], (fractions * mass[..., None]).sum(1) / mass.sum(1)[:, None], dtype)
    for key in ('temperature', 'concentration'):
        old = state[key][:, :7].astype(float)
        low, high = old.min(1), old.max(1)
        center = old[:, 0]
        delta = ((old[:, 1] - center) + (center - old[:, 4])) / 8
        magnitude = np.minimum(np.abs(delta), np.minimum(high - center, center - low))
        for slot, sign in ((0, -1), (2, 1)):
            expected = center + sign * np.copysign(magnitude, delta)
            reference_check(result[key][:, slot], np.clip(expected, low, high), dtype)
            assert np.all((result[key][:, slot] >= low) & (result[key][:, slot] <= high))


@pytest.mark.parametrize('key,value', [('heat_capacity', 0), ('concentration', 1.1), ('pair', -1)])
def test_invalid_input(dtype, key, value):
    state = cloud(dtype)
    state[key][0, 0] = value
    with pytest.raises(ValueError, match=key):
        apply(state, [(40, -1)], [1])


def _cloud(requests, *, size=8, environments=1):
    def repeat(values, dtype=np.float32):
        array = np.asarray(values, dtype)
        return np.broadcast_to(array, (environments, *array.shape)).copy()

    positions = np.zeros((size, 3), np.float32)
    positions[1:7] = np.vstack((np.eye(3), -np.eye(3)))
    slots = np.arange(size)
    ids = np.full(size, -1, np.int64)
    ids[:7] = [41, 27, 33, 15, 59, 61, 70]
    fields = [300, 0.5, 0.5] + positions @ np.array([[8, 0.25, 0], [-4, 0, 0.125], [2, -0.125, 0.25]])
    state = dict(pos=repeat(positions), vel=repeat(positions * 2 + slots[:, None]), mass=repeat(slots + 1),
                 temperature=repeat(fields[:, 0]), concentration=repeat(fields[:, 1:]),
                 heat_capacity=repeat(16 - slots), smoothing_length=repeat(1 + slots / 8),
                 material_params=repeat(np.stack((slots, -slots), axis=-1)),
                 material_id=repeat(slots * 0 + 9, np.int64),
                 valid=repeat(slots < 7, bool), particle_id=repeat(ids, np.int64),
                 next_id=repeat(100, np.int64), request=repeat(requests, np.int64),
                 request_valid=repeat(np.ones(len(requests)), bool),
                 pair=repeat([[0, 1], [2, 0], [0, 3], [4, 0], [0, 5], [6, 0], [-1, 999]], np.int32),
                 pair_valid=repeat([1, 1, 1, 1, 1, 1, 0], bool))
    for field in state.values():
        if field.dtype == np.float32:
            field[~state['valid']] = np.nan
    return state


def _compare(actual, expected):
    assert actual.keys() == expected.keys()
    worst = (0., '', 0)
    for name, value in expected.items():
        result = actual[name]
        assert result.shape == value.shape and result.dtype == value.dtype, name
        if value.dtype != np.float32:
            np.testing.assert_array_equal(result, value, err_msg=name)
            continue
        assert np.isfinite(result).all(), name
        if not value.size:
            continue
        reference = value.astype(np.float64)
        ratio = abs(result - reference) / ((abs(reference) + 1) * 16 * np.finfo(np.float32).eps)
        where = np.unravel_index(ratio.argmax(), ratio.shape)
        worst = max(worst, (float(ratio[where]), name, int(where[0])))
        assert ratio[where] <= 1, (name, where, result[where], value[where], ratio[where])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, tmp_path, monkeypatch):
    import nki

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.core.sph_thermal_resample import kernel as device
    from tests.support import kernel_contract_checks as _testing

    launches = 0

    def compiled(kernel, args):
        nonlocal launches
        from tests.support import compiled

        folder = tmp_path / str(launches)
        folder.mkdir()
        launches += 1
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0 and 0 < kernel.sbuf_peak <= _conv.CAPACITY
        return outputs

    def execute(state, count=2, reference=None):
        expected = sph_thermal_resample(**(state if reference is None else reference), split_count=count)
        before = {name: field.copy() for name, field in state.items()}
        environments = len(state['valid'])
        if request.param == 'nki':
            with _testing.simulator_only(), patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
                actual = device.run(**state, split_count=count)
            assert simulate.call_count == (environments + 127) // 128
        else:
            previous = launches
            actual = device._run(SimpleNamespace(nenv=environments, **state), count, 1, compiled)
            assert launches - previous == (environments + 127) // 128
        _compare(actual, expected)
        for name, field in state.items():
            np.testing.assert_array_equal(field, before[name])
        return actual, expected

    return execute


def test_extrema(check):
    state = _cloud([[41, -1]])
    state['smoothing_length'][0, 0] = 4
    state['temperature'][0, [1, 4]] = [312, 296]
    state['concentration'][0, 1:7, 1] = 0.9
    result, _ = check(state)
    np.testing.assert_array_equal(result['temperature'][0, [0, 7]], [296, 304])
    np.testing.assert_array_equal(result['concentration'][0, [0, 7], 1], 0.5)


def test_reuse_old_neighborhood(check):
    state = _cloud([[41, -1], [59, 27]], size=13, environments=3)
    state['next_id'][:] = (1 << 48) - 2
    state['material_id'][:, 0] = (1 << 55) + 1
    state['pair'][1, -1] = [1, 0]
    state['pair_valid'][1, -1] = True
    state['temperature'][1, 1] += 6
    state['pair_valid'][2, [2, 5]] = False
    result, _ = check(state, 8)
    np.testing.assert_array_equal(result['particle_id'][0, [4, 7, 8, 9, 10, 11, 12]],
                                  np.arange((1 << 48) - 2, (1 << 48) + 5))
    np.testing.assert_array_equal(result['temperature'][:, 4], [299.5, 298.5, 300])
    np.testing.assert_array_equal(result['material_id'][:, 4], (1 << 55) + 1)


def test_unequal_capacity(check):
    state = _cloud([[41, 27]])
    state['mass'][0, :2] = [1, 3]
    state['heat_capacity'][0, :2] = [9, 1]
    state['temperature'][0, :2] = [400, 200]
    state['concentration'][0, :2] = [[1, 0], [0, 1]]
    result, _ = check(state)
    assert result['temperature'][0, 1] == 380
    np.testing.assert_array_equal(result['concentration'][0, 1], [0.25, 0.75])


def test_scale_and_rank(check):
    state = _cloud([[41, -1]], environments=4)
    state['pos'][0] *= 1.e-9
    state['smoothing_length'][0] *= 1.e-9
    state['pos'][1, :, 2] *= 0.0007
    state['pos'][2, :, 2] *= 0.0005
    state['pos'][3, :, 1] += state['pos'][3, :, 0] / 2
    result, _ = check(state)
    np.testing.assert_allclose(result['temperature'][:, 7], [302, 302, 300, 302.5], rtol=16 * np.finfo(np.float32).eps)


def test_conflict_and_priority(check):
    state = _cloud([[41, -1], [27, 41], [33, 27], [27, 33], [61, 70], [100, -1], [41, -1]])
    state['material_id'][0, 6] += 1 << 40
    result, _ = check(state)
    np.testing.assert_array_equal(result['status'], [[1, 4, 1, 4, 3, 2, 4]])
    assert result['particle_id'][0, 2] == 100


def test_no_space_and_disabled(check):
    state = _cloud([[41, -1], [15, -1], [27, 33]], environments=3)
    state['request_valid'][:, 2] = False
    state['request_valid'][1] = False
    state['request_valid'][2, 2] = True
    result, _ = check(state)
    np.testing.assert_array_equal(result['status'], [[5, 1, 0], [0, 0, 0], [1, 1, 1]])
    np.testing.assert_array_equal(result['overflow'], [True, False, False])
    np.testing.assert_array_equal(result['neighbors_dirty'], [True, False, True])


def test_resubmit_frame(check):
    state = _cloud([[41, -1]])
    first, reference = check(state)

    def next_frame(frame, requests):
        data = {name: frame.get(name, field) for name, field in state.items()}
        data['request'] = np.array([requests], np.int64)
        data['request_valid'] = np.ones((1, len(requests)), bool)
        data['pair_valid'] = np.zeros_like(state['pair_valid'])
        return data

    requests = [[100, 41], [15, -1]]
    second, expected = check(next_frame(first, requests), reference=next_frame(reference, requests))
    assert second['particle_id'][0, 7] == 101
    assert second['temperature'][0, 7] == state['temperature'][0, 3]
    requests = [[100, 15], [101, 15]]
    third, _ = check(next_frame(second, requests), reference=next_frame(expected, requests))
    np.testing.assert_array_equal(third['status'], [[2, 1]])


def test_tail_129(check):
    state = _cloud([[41, -1], [27, 33]], environments=129)
    rng = np.random.default_rng(149)
    for name in ('temperature', 'mass', 'heat_capacity', 'concentration', 'smoothing_length'):
        field = state[name][:, :7]
        field[:] = rng.uniform(0.05, 1 if name == 'concentration' else 20, field.shape)
    state['request_valid'][1::3, 1] = False
    state['request'][-1, 0] = [15, -1]
    state['next_id'] += np.arange(129) << 32
    result, _ = check(state)
    assert result['particle_id'][-1, 2] == (128 << 32) + 100
