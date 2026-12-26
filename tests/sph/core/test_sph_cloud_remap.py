"""Independent dense transfer matrices and analytical SPH balances.

Both physical execution paths against the float32 interface.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.core.sph_cloud_remap.reference import sph_cloud_remap
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def cloud(dtype, environments=1, sources=7, targets=5, channels=3):
    rng = np.random.default_rng(6301)
    shape = environments, sources
    samples = environments, targets
    return dict(pos=(rng.integers(-6, 7, (*shape, 3)) / 8).astype(dtype),
                target_pos=(rng.integers(-6, 7, (*samples, 3)) / 8).astype(dtype),
                valid=rng.random(shape) > 0.15, target_valid=rng.random(samples) > 0.2,
                mass=rng.uniform(0.25, 4, shape).astype(dtype), vel=rng.uniform(-2, 2, (*shape, 3)).astype(dtype),
                temperature=rng.uniform(200, 400, shape).astype(dtype),
                heat_capacity=rng.uniform(1, 12, shape).astype(dtype),
                concentration=rng.random((*shape, channels)).astype(dtype), smoothing_length=dtype(1.125))


def check(actual, expected, dtype, scale=None):
    if scale is None:
        assert actual.dtype == dtype
    reference = np.asarray(expected, float)
    assert actual.shape == reference.shape
    error = np.abs(actual.astype(float) - reference)
    bound = 16 * np.finfo(dtype).eps * (1 + (np.abs(reference) if scale is None else scale))
    ratio = np.max(error / bound, initial=0)
    assert ratio <= 1


def verify(state):
    result = sph_cloud_remap(**state)
    dtype = state['pos'].dtype.type
    valid, enabled = state['valid'], state['target_valid']
    matrix = np.zeros((*valid.shape, enabled.shape[1]))
    radius = float(state['smoothing_length'])
    for env, source in zip(*np.nonzero(valid), strict=True):
        for target in np.flatnonzero(enabled[env]):
            offset = state['pos'][env, source].astype(float) - state['target_pos'][env, target].astype(float)
            matrix[env, source, target] = max(radius**2 - offset @ offset, 0.0)**3
    rows = matrix.sum(axis=2, keepdims=True)
    cols = matrix.sum(axis=1, keepdims=True)
    forward = matrix / np.where(rows == 0, 1, rows)
    reverse = matrix / np.where(cols == 0, 1, cols)
    covered = rows[..., 0] > 0
    received = cols[:, 0] > 0
    missing = valid & ~covered
    for name, expected in [('source_covered', covered), ('target_covered', received), ('unallocated', missing)]:
        np.testing.assert_array_equal(result[name], expected, strict=True)
    for name, expected in [('source_weight', forward), ('target_weight', reverse)]:
        check(result[name], expected, dtype)
        np.testing.assert_array_equal(result[name][matrix == 0], 0)

    def active(name):
        values = state[name].astype(float)
        values[~valid] = 0
        return values

    mass, capacity = active('mass'), active('heat_capacity')
    amounts = dict(mass=mass, momentum=mass[..., None] * active('vel'), heat_capacity=capacity,
                   heat=capacity * active('temperature'), species_mass=mass[..., None] * active('concentration'))
    expected = {}
    for name, values in amounts.items():
        expected[name] = np.einsum('est,es...->et...', forward, values)
        remainder = np.einsum('es,es...->e...', missing, values)
        check(result[name], expected[name], dtype)
        residual = result['unallocated_' + name]
        check(residual, remainder, dtype)
        np.testing.assert_array_equal(residual[~missing.any(axis=1)], 0)
        total = result[name].sum(axis=1, dtype=float) + residual
        check(total, values.sum(axis=1), dtype, np.abs(values).sum(axis=1))
    for name, numerator, denominator in [('vel', 'momentum', 'mass'), ('temperature', 'heat', 'heat_capacity'),
                                         ('concentration', 'species_mass', 'mass')]:
        field = np.zeros_like(expected[numerator])
        divisor = expected[denominator][received]
        field[received] = expected[numerator][received] / (divisor if field.ndim == 2 else divisor[:, None])
        check(result[name], field, dtype)
    for name in (*amounts, 'vel', 'temperature', 'concentration'):
        np.testing.assert_array_equal(result[name][~received], 0)
    return result


@pytest.mark.parametrize('shape', [(1, 11, 6, 4), (7, 3, 9, 1), (129, 8, 5, 3),
                                   (0, 4, 6, 2), (2, 0, 3, 1), (3, 4, 0, 2)])
def test_dense_matrix(dtype, shape):
    verify(cloud(dtype, *shape))


def test_irregular_clouds(dtype):
    state = cloud(dtype, 7, 9, 13)
    rng = np.random.default_rng(632)
    for name in ('pos', 'target_pos'):
        state[name][:] = rng.uniform(-0.5, 0.5, state[name].shape)
    state['smoothing_length'] = dtype(1.07)
    for field in state.values():
        if isinstance(field, np.ndarray):
            field.setflags(write=False)
    verify(state)


def test_sparse_and_masked(dtype):
    state = cloud(dtype, 3, 4, 3)
    state['valid'][:] = [True, True, True, False]
    state['target_valid'][:] = [True, False, True]
    state['pos'][:] = [[0, 0, 0], [5, 0, 0], [9, 0, 0], [np.nan]*3]
    state['target_pos'][:] = [[0, 0, 0], [np.inf]*3, [10.125, 0, 0]]
    state['valid'][1] = False
    state['target_valid'][2] = False
    for name in ('mass', 'temperature', 'heat_capacity', 'vel', 'concentration'):
        state[name][~state['valid']] = np.nan
    result = verify(state)
    np.testing.assert_array_equal(result['unallocated'][0], [False, True, True, False])
    np.testing.assert_array_equal(result['target_covered'][0], [True, False, False])


def test_unequal_capacity_mix(dtype):
    state = cloud(dtype, 1, 2, 1, 2)
    for name in ('valid', 'target_valid'):
        state[name][:] = True
    state['pos'][:] = state['target_pos'][:] = 0
    state['mass'][:] = [1, 3]
    state['vel'][:] = [[4, -3, 2], [0, 1, 2]]
    state['heat_capacity'][:] = [9, 1]
    state['temperature'][:] = [400, 200]
    state['concentration'][:] = [[1, 0], [0, 1]]
    result = verify(state)
    np.testing.assert_array_equal(result['temperature'], [[380]])
    np.testing.assert_array_equal(result['vel'], [[[1, 0, 2]]])
    np.testing.assert_array_equal(result['concentration'], [[[0.25, 0.75]]])


def test_constant_fields(dtype):
    state = cloud(dtype, 7)
    state['vel'][:] = [1.5, 0, -2]
    state['temperature'][:] = 315
    state['concentration'][:] = [1, 0.25, 0]
    result = verify(state)
    covered = result['target_covered']
    assert covered.any()
    for name in ('vel', 'temperature', 'concentration'):
        values = result[name][covered]
        check(values, np.broadcast_to(state[name][0, 0], values.shape), dtype)


def test_target_permutation(dtype):
    state = cloud(dtype, 7)
    original = verify(state)
    order = [3, 0, 4, 2, 1]
    for name in ('target_pos', 'target_valid'):
        state[name] = state[name][:, order]
    reordered = verify(state)
    for name, values in original.items():
        if name.endswith('_weight'):
            expected = values[:, :, order]
        elif name.startswith('unallocated') or name == 'source_covered':
            np.testing.assert_array_equal(reordered[name], values)
            continue
        else:
            expected = values[:, order]
        if values.dtype == bool:
            np.testing.assert_array_equal(reordered[name], expected)
        else:
            check(reordered[name], expected, dtype)


def test_duplicate_targets(dtype):
    state = cloud(dtype, 1, 1, 3)
    state['valid'][:] = state['target_valid'][:] = True
    state['pos'][:] = 0
    state['target_pos'][:] = [[0, 0, 0], [0, 0, 0], [0, 0, 0.5]]
    state['smoothing_length'] = dtype(1)
    result = verify(state)
    check(result['source_weight'], np.array([[[64, 64, 27]]]) / 155, dtype)
    np.testing.assert_array_equal(result['target_weight'], 1)


@pytest.mark.parametrize(('name', 'value'), [('smoothing_length', 0), ('mass', -1), ('heat_capacity', 0),
                                             ('concentration', 1.1), ('target_pos', np.nan)])
def test_invalid_inputs(dtype, name, value):
    state = cloud(dtype)
    state[name] = np.full_like(state[name], value)
    with pytest.raises(ValueError, match=name):
        sph_cloud_remap(**state)


TOL = 16 * np.finfo(np.float32).eps


def _cloud(nenv, sources, targets, channels):
    rng = np.random.default_rng(163)
    shape = nenv, sources
    samples = nenv, targets
    return dict(pos=rng.uniform(-.8, .8, (*shape, 3)).astype(np.float32),
                target_pos=rng.uniform(-.8, .8, (*samples, 3)).astype(np.float32),
                valid=rng.random(shape) > .15, target_valid=rng.random(samples) > .2,
                mass=rng.uniform(.25, 5, shape).astype(np.float32),
                heat_capacity=rng.uniform(1, 12, shape).astype(np.float32),
                temperature=rng.uniform(200, 450, shape).astype(np.float32),
                vel=rng.uniform(-2, 2, (*shape, 3)).astype(np.float32),
                concentration=rng.random((*shape, channels), dtype=np.float32), smoothing_length=np.float32(1.13))


def _case(kind):
    if kind == 'tail':
        return _cloud(129, 7, 5, 3)
    if kind == 'empty_targets':
        return _cloud(7, 4, 0, 2)
    if kind == 'empty_sources':
        return _cloud(3, 0, 5, 1)
    if kind == 'single':
        data = _cloud(1, 1, 1, 1)
    else:
        data = _cloud(7, 4, 4, 2)
    data['valid'][:] = True
    data['target_valid'][:] = True
    if kind == 'permutation':
        data['pos'][:] = 0
        data['pos'][..., 0] = [0, 2, 4, 6]
        data['target_pos'][:] = data['pos'][:, [2, 0, 3, 1]]
    elif kind == 'partial':
        data['pos'][:, :2] = 0
        data['pos'][:, 2:] = 7
        data['target_pos'][:, 0] = 0
        data['target_pos'][:, 1:] = -5
    elif kind == 'duplicate':
        data['target_pos'][:, 1:] = data['target_pos'][:, :1]
        data['smoothing_length'] = np.float32(3.)
    elif kind == 'masked':
        data['valid'][::2, 1:] = False
        data['target_valid'][1::2] = False
        for name in ('pos', 'mass', 'vel', 'heat_capacity', 'temperature', 'concentration'):
            data[name][~data['valid']] = np.nan
        data['target_pos'][~data['target_valid']] = np.inf
    elif kind == 'mix' or kind == 'single':
        data['pos'][:] = data['target_pos'][:] = 0
        if kind == 'mix':
            data['mass'][:] = [1, 2, 3, 4]
            data['heat_capacity'][:] = [8, 4, 2, 1]
            data['target_valid'][:, 1:] = False
    elif kind == 'grouped':
        data['valid'][1::2] = False
    return data


def _check(actual, expected, data):
    assert actual.keys() == expected.keys()
    delta = data['pos'][:, :, None] - data['target_pos'][:, None, :]
    radius2 = data['smoothing_length'] ** 2
    active = data['valid'][:, :, None] & data['target_valid'][:, None, :]
    near = np.count_nonzero(active & (abs((delta * delta).sum(-1) - radius2) < TOL * (radius2 + 1)))
    assert 100 * near <= active.sum()
    for name, reference in expected.items():
        value = actual[name]
        assert value.shape == reference.shape and value.dtype == reference.dtype, name
        if reference.dtype == bool:
            np.testing.assert_array_equal(value, reference, err_msg=name)
            continue
        assert np.isfinite(value).all(), name
        np.testing.assert_array_equal(value[reference == 0], 0, err_msg=name)
        error = abs(value.astype(float) - reference)
        ratio = error / (TOL * (1 + abs(reference.astype(float))))
        assert ratio.max(initial=0) <= 1, name


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize('kind', ['single', 'partial', 'permutation', 'duplicate', 'mix', 'masked',
                                  'empty_targets', 'empty_sources', 'grouped', 'tail'])
def test_cloud_remap(kind, level, tmp_path, monkeypatch):
    from neuron_sim.sph.core.sph_cloud_remap import kernel as remap

    data = _case(kind)
    group = 2 if kind == 'grouped' else 1
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    expected = sph_cloud_remap(**data)
    if level == 'nki':
        actual = remap.run(**data, G=group)
    else:
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled.fresh()

        def launch(kernel, args):
            folder = tmp_path / str(len(list(tmp_path.iterdir())))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            counts = compiler.instruction_counts(folder)
            assert Path(neff).stat().st_size > 0 and counts['TENSOR_REDUCE'] > 0
            return outputs

        actual = remap._run(data, group, launch)
    _check(actual, expected, data)
