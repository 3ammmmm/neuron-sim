"""Identical raw snapshots for NKI, compiled trn2 and the reference.

Closed two-body solution and independent material-point assembly.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.deformable.sph_fem_heat_exchange.reference import sph_fem_heat_exchange as numpy_ref
from neuron_sim.coupling.deformable.sph_fem_heat_exchange.reference import sph_fem_heat_exchange
from tests.support import compiled as compile_support

REFERENCE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], np.float32)
TETS = np.array([[0, 1, 2, 3], [0, 2, 1, 4], [1, 1, 2, 4]])


def _frame(count):
    def batch(values):
        return np.repeat(np.array(values, np.float32)[None], count, axis=0)

    env = np.arange(count, dtype=np.float32)
    position = batch(REFERENCE)
    position[:, 3, 0] = env / 256
    position[:, 1, 1] = env / 512
    pos = batch([[.125, 0, .25], [.5, .125, -.25], [2, 0, 0]])
    pos[:, 1, 0] += env / 512
    return dict(reference=REFERENCE, tets=TETS, position=position, pos=pos,
                faces=np.array([[3, 0, 1], [1, 3, 0], [4, 1, 0], [0, 1, 2]]),
                weights=np.array([[.25, .625, .125], [.5, .125, .375], [.25, .25, .5], [.5, .25, .25]], np.float32),
                temperature=batch([1, 9, 6]), heat_capacity=batch([2, 4, 1]), valid=True,
                node_temperature=batch([8, 4, 1, 6, 3]), node_capacity=batch([4, 3, 2, 1, 5]),
                conductance=[2, 1, 3, 4], dt=(1 + env % 5) / 16, max_heat_rate=[1, 8, 2, 3], smoothing_length=1.)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from neuron_sim.coupling.deformable.sph_fem_heat_exchange import kernel as device

    leaf = device.build(reference=REFERENCE, tets=TETS, count=3, samples=4)
    compiler = compile_support.namespace() if request.param == 'trn2' else None

    def evaluate(frame):
        data = device.prepare(leaf, **frame)
        chunks = []
        for args in leaf.batches(data):
            if compiler is None:
                outputs = leaf.simulate_batch(*args)
            else:
                folder = str(tmp_path_factory.mktemp('heat'))
                neff, outputs = compiler['compile_trn2'](leaf.function, *args, artifacts_dir=folder,
                                                        simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            chunks.append(outputs)
        result = {}
        for name, parts in zip(leaf.writes, zip(*chunks, strict=True), strict=True):
            values = np.concatenate(parts)[:data.nenv, 0]
            if name == 'boundary_valid':
                assert values.dtype == np.int32 and np.isin(values, [0, 1]).all()
                values = values.astype(bool)
            if name not in ('boundary_pos', 'fluid_weights'):
                values = values.squeeze(-1)
            result[name] = values.squeeze(-1) if name == 'boundary_heat' else values
        return result

    return evaluate


def _check(actual, expected, frame):
    assert actual.keys() == expected.keys()
    worst = (0., '', 0)
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype
        if name == 'boundary_valid':
            np.testing.assert_array_equal(value, target)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(np.isfinite(value), finite)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        np.testing.assert_array_equal(value[target == 0], 0, err_msg=name)
        if name in ('temperature', 'node_temperature'):
            unchanged = target == frame[name]
            np.testing.assert_array_equal(value[unchanged].view(np.uint32), target[unchanged].view(np.uint32))
        ratio = np.zeros(target.shape, np.float64)
        reference = target[finite].astype(np.float64)
        ratio[finite] = abs(value[finite] - reference) / ((1 + abs(reference)) * 16 * np.finfo(np.float32).eps)
        worst = max(worst, (float(ratio.max()), name, int(np.unravel_index(ratio.argmax(), ratio.shape)[0])))
        assert ratio.max() <= 1, worst


def _balance(frame, result):
    terms = []
    for name, capacity in [('temperature', 'heat_capacity'), ('node_temperature', 'node_capacity')]:
        terms.extend((result[name].astype(float) * frame[capacity], -frame[name].astype(float) * frame[capacity]))
    energy = np.concatenate(terms, axis=1)
    heat = np.concatenate((result['heat'], result['node_heat']), axis=1).astype(float)
    for values, target in [(energy, result['boundary_heat']), (heat, 0.)]:
        error = abs(values.sum(axis=1) - target)
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(values).sum(axis=1))
        assert (error <= bound).all(), (error / bound).max()


@pytest.mark.parametrize('count', [1, 7, 129])
def test_two_steps(launch, count):
    frame = _frame(count)
    first = launch(frame)
    expected = numpy_ref(**frame)
    _check(first, expected, frame)
    _balance(frame, first)
    assert first['boundary_valid'][:, :3].all() and not first['boundary_valid'][:, 3].any()
    assert first['sample_heat'][0, 0] == frame['dt'][0]
    frame.update(fixed=[False, True, False], node_fixed=[True, False, False, False, False])
    frame['position'][:, 4, 1] = .375
    frame['faces'][0] = [2, 0, 4]
    frame['weights'][1] = [.375, .375, .25]
    frame['position'][::3, 3] = frame['position'][::3, 1]
    frame['pos'][1::4] += 4
    temperatures = ('temperature', 'node_temperature')
    frame.update({name: first[name] for name in temperatures})
    second = launch(frame)
    reference = numpy_ref(**{**frame, **{name: expected[name] for name in temperatures}})
    _check(second, reference, frame)
    _balance(frame, second)
    assert not second['boundary_valid'][::3, 1].any()
    assert second['boundary_heat'][0] != 0
    assert not second['sample_heat'][1::4].any()


@pytest.mark.parametrize('case', ['empty', 'invalid', 'insulated', 'reservoirs', 'large'])
def test_boundary_modes(launch, case):
    frame = _frame(7)
    if case == 'empty':
        frame['pos'] += 5
    elif case == 'invalid':
        frame['temperature'][0, 0] = np.nan
        frame['pos'][1, 1] = np.nan
        frame['node_capacity'][2, 3] = 0
        frame['node_temperature'][3, 1] = np.inf
        frame['heat_capacity'][4, 0] = np.inf
        frame['valid'] = np.ones((7, 3), bool)
        frame['valid'][5] = False
        frame['weights'][0] = [0, 1, 0]
    elif case == 'insulated':
        frame.update(conductance=[0., 1., 0., 1.], max_heat_rate=[np.inf, 0., 1., 2.])
        frame['dt'][::2] = 0
    elif case == 'reservoirs':
        frame.update(fixed=True, node_fixed=True, max_heat_rate=.5)
        frame['temperature'][::2] += 12
    else:
        frame.update(conductance=[32., 100., 250., 0.], max_heat_rate=np.inf)
    result = launch(frame)
    _check(result, numpy_ref(**frame), frame)
    if case in ('empty', 'insulated'):
        assert not result['sample_heat'].any()
    if case == 'reservoirs':
        assert result['sample_heat'].min() < 0 < result['sample_heat'].max()


@pytest.mark.parametrize('missing', ['temperature', 'node_temperature'])
def test_reject_missing_commit(launch, missing):
    frame = _frame(1)
    expected = numpy_ref(**frame)
    actual = launch(frame)
    _check(actual, expected, frame)
    _balance(frame, actual)
    with pytest.raises(AssertionError):
        _check({**actual, missing: frame[missing]}, expected, frame)
    with pytest.raises(AssertionError):
        _balance(frame, {**actual, missing: frame[missing]})


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected, scale=None):
    expected = np.asarray(expected, dtype=np.float64)
    if scale is None:
        scale = abs(expected)
    error = abs(actual.astype(np.float64) - expected)
    ratio = error / (16 * np.finfo(actual.dtype).eps * (scale + 1))
    assert np.all(ratio <= 1), ratio.max()


def scene(dtype, count=1):
    def batch(values):
        return np.repeat(np.array(values, dtype=dtype)[None], count, axis=0)

    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], dtype=dtype)
    return dict(pos=batch([[0, 0, 0]]), temperature=batch([2]), heat_capacity=batch([2]), valid=True,
                reference=reference, tets=np.array([[0, 1, 2, 3], [0, 2, 1, 4]]), position=batch(reference),
                node_temperature=batch([8, 4, 1, 6, 3]), node_capacity=batch([4, 3, 2, 1, 5]),
                faces=np.array([[3, 0, 1]]), weights=np.array([[0, 1, 0]], dtype=dtype),
                smoothing_length=1, conductance=3, dt=.5)


def balance(data, result):
    terms = []
    for prefix, capacity in [('', 'heat_capacity'), ('node_', 'node_capacity')]:
        old = data[prefix + 'temperature'].astype(float)
        new = result[prefix + 'temperature'].astype(float)
        terms.extend([new * data[capacity], -old * data[capacity]])
    energy = np.concatenate(terms, axis=1)
    check(result['boundary_heat'], energy.sum(axis=1), abs(energy).sum(axis=1))
    heat = np.concatenate([result['heat'], result['node_heat']], axis=1)
    check(heat.sum(axis=1), 0, abs(heat.astype(float)).sum(axis=1))


@pytest.mark.parametrize('initial', [2, 8, 14])
def test_two_capacities(dtype, initial):
    data = scene(dtype)
    data['temperature'][:] = initial
    result = sph_fem_heat_exchange(**data)
    mean = (2 * initial + 4 * 8) / 6
    decay = math.exp(-3 * .5 * (1 / 2 + 1 / 4))
    fluid = mean + (initial - mean) * decay
    solid = mean + (8 - mean) * decay
    check(result['temperature'], [[fluid]])
    check(result['node_temperature'], [[solid, 4, 1, 6, 3]])
    check(result['sample_heat'], [[2 * (fluid - initial)]])
    check(result['node_heat'], [[4 * (solid - 8), 0, 0, 0, 0]])
    np.testing.assert_array_equal(result['boundary_heat'], 0)
    balance(data, result)


@pytest.mark.parametrize('closed', [True, False])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_material_points(dtype, count, closed):
    data = scene(dtype, count)
    offset = np.arange(count, dtype=dtype)
    data['position'][:, 3, 0] = offset / 256
    data['position'][:, 1, 1] = offset / 512
    data.update(faces=np.array([[3, 0, 1], [1, 3, 0], [4, 1, 0], [0, 1, 2]]),
                weights=np.array([[.25, .625, .125], [.5, .125, .375], [.25, .25, .5], [.5, .25, .25]], dtype),
                pos=np.tile(np.array([[.125, 0, .25], [.5, .125, -.25], [2, 0, 0]], dtype), (count, 1, 1)),
                temperature=np.tile(np.array([1, 9, 6], dtype), (count, 1)),
                heat_capacity=np.tile(np.array([2, 4, 1], dtype), (count, 1)),
                conductance=[2, 1, 3, 4], dt=(1 + offset % 5) / 16, max_heat_rate=[1, 8, 2, 3],
                fixed=[False, not closed, False], node_fixed=[False, not closed, False, False, False])
    data['pos'][:, 1, 0] += offset / 512
    result = sph_fem_heat_exchange(**data)
    shape = np.array([[.625, .125, 0, .25, 0], [.375, .5, 0, .125, 0], [.5, .25, 0, 0, .25]])
    for name, value in result.items():
        assert value.dtype == (bool if name == 'boundary_valid' else dtype)
    for env in range(count):
        points = shape @ data['position'][env]
        particle = data['temperature'][env].astype(float)
        node = data['node_temperature'][env].astype(float)
        fluid_inverse = np.diag([.5, closed / 4, 1])
        solid_inverse = np.diag([.25, closed / 3, .5, 1, .2])
        weights = np.zeros((4, 3))
        requested = np.zeros(4)
        actual = np.zeros(4)
        for sample, point in enumerate(points):
            kernel = [max(0, 1 - math.dist(point, pos)**2)**3 for pos in data['pos'][env]]
            row = weights[sample] = np.array(kernel) / sum(kernel)
            basis = shape[sample]
            capacity = 1 / (row @ fluid_inverse @ row + basis @ solid_inverse @ basis)
            duration = float(data['dt'][env])
            decay = math.exp(-duration * data['conductance'][sample] / capacity)
            requested[sample] = capacity * (basis @ node - row @ particle) * (1 - decay)
            bound = duration * data['max_heat_rate'][sample]
            actual[sample] = max(-bound, min(bound, requested[sample]))
        heat = weights.T @ actual
        feedback = -shape.T @ actual[:3]
        absorbed = 0 if closed else heat[1]
        solid_absorbed = 0 if closed else feedback[1]
        expected = dict(boundary_pos=np.vstack([points, np.zeros(3)]), fluid_weights=weights,
                        fluid_temperature=weights @ particle, surface_temperature=np.r_[shape @ node, 0],
                        requested_heat=requested, sample_heat=actual, heat=heat, node_heat=feedback,
                        temperature=particle + fluid_inverse @ heat, node_temperature=node + solid_inverse @ feedback,
                        fixed_heat=[0, absorbed, 0], node_fixed_heat=[0, solid_absorbed, 0, 0, 0],
                        boundary_heat=-absorbed - solid_absorbed)
        np.testing.assert_array_equal(result['boundary_valid'][env], [True, True, True, False])
        for name, target in expected.items():
            check(result[name][env], target)
    if closed:
        np.testing.assert_array_equal(result['boundary_heat'], 0)
    else:
        for name in ['temperature', 'node_temperature']:
            np.testing.assert_array_equal(result[name][:, 1], data[name][:, 1])
    np.testing.assert_array_equal(result['temperature'][:, 2], data['temperature'][:, 2])
    balance(data, result)


@pytest.mark.parametrize('missing', ['temperature', 'node_temperature'])
def test_balance_rejects_one_sided_commit(dtype, missing):
    data = scene(dtype)
    result = sph_fem_heat_exchange(**data)
    balance(data, result)
    with pytest.raises(AssertionError):
        balance(data, {**result, missing: data[missing]})


@pytest.mark.parametrize('fixed,node_fixed', [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize('sign', [-1, 1])
def test_limited_reservoirs(dtype, fixed, node_fixed, sign):
    data = scene(dtype)
    data['temperature'][:] = 8 - sign * 6
    result = sph_fem_heat_exchange(**data, fixed=fixed, node_fixed=node_fixed, max_heat_rate=2)
    assert sign * result['requested_heat'].item() > 1
    if fixed and node_fixed:
        assert result['requested_heat'].item() == sign * 9
    assert result['sample_heat'].item() == sign
    assert result['heat'].item() == sign
    assert result['node_heat'][0, 0] == -sign
    assert result['fixed_heat'].item() == sign * fixed
    assert result['node_fixed_heat'][0, 0] == -sign * node_fixed
    assert result['boundary_heat'].item() == sign * (node_fixed - fixed)
    assert result['temperature'].item() == 8 - sign * 6 + sign * (not fixed) / 2
    assert result['node_temperature'][0, 0] == 8 - sign * (not node_fixed) / 4
    balance(data, result)


def test_rebuild_surface(dtype):
    data = scene(dtype, 3)
    data['position'][1, 0, 1] = 2
    data['position'][2, 3] = data['position'][2, 1]
    result = sph_fem_heat_exchange(**data)
    np.testing.assert_array_equal(result['boundary_valid'][:, 0], [True, True, False])
    np.testing.assert_array_equal(result['fluid_weights'][:, 0, 0], [1, 0, 0])
    assert result['heat'][0, 0] > 0
    for name in ['temperature', 'node_temperature']:
        np.testing.assert_array_equal(result[name][1:], data[name][1:])
    data['position'][1, 0, 1] = .25
    assert sph_fem_heat_exchange(**data)['heat'][1, 0] > 0


@pytest.mark.parametrize('change', [dict(valid=False), dict(conductance=0), dict(max_heat_rate=0), dict(dt=0),
                                    dict(heat_capacity=0), dict(node_capacity=0), dict(pos=[[[2, 0, 0]]])])
def test_inactive(dtype, change):
    data = scene(dtype)
    data.update(change)
    data['pos'] = np.asarray(data['pos'], dtype=dtype)
    result = sph_fem_heat_exchange(**data)
    for name in ['sample_heat', 'heat', 'node_heat', 'boundary_heat']:
        np.testing.assert_array_equal(result[name], 0)
    for name in ['temperature', 'node_temperature']:
        np.testing.assert_array_equal(result[name], data[name])


def test_bad_slots_do_not_pollute(dtype):
    data = scene(dtype)
    data.update(pos=np.array([[[0, 0, 0], [np.nan, 0, 0], [0, 0, 0]]], dtype),
                temperature=np.array([[2, 10, np.nan]], dtype), heat_capacity=2)
    data['node_temperature'][0, 3] = np.nan
    with np.errstate(all='raise'):
        result = sph_fem_heat_exchange(**data)
    np.testing.assert_array_equal(result['fluid_weights'], [[[1, 0, 0]]])
    np.testing.assert_array_equal(result['temperature'][0, 1:], [10, np.nan])
    assert np.isnan(result['node_temperature'][0, 3])
    check(result['sample_heat'], [[8 * (1 - math.exp(-1.125))]])


@pytest.mark.parametrize('empty', ['particles', 'samples'])
def test_empty(dtype, empty):
    data = scene(dtype)
    if empty == 'particles':
        for name in ['pos', 'temperature', 'heat_capacity']:
            data[name] = data[name][:, :0]
    else:
        for name in ['faces', 'weights']:
            data[name] = data[name][:0]
    result = sph_fem_heat_exchange(**data)
    assert result['fluid_weights'].shape == (1, len(data['faces']), data['pos'].shape[1])
    for name in ['temperature', 'node_temperature']:
        np.testing.assert_array_equal(result[name], data[name])


@pytest.mark.parametrize('field,value', [('smoothing_length', 0), ('dt', -1), ('dt', np.inf),
                                         ('conductance', -1), ('max_heat_rate', np.nan),
                                         ('weights', [[.5, .5, .5]]), ('weights', [[-1, 1, 1]]),
                                         ('temperature', [2]), ('faces', [[0, 1, -1]])])
def test_invalid_inputs(dtype, field, value):
    data = scene(dtype)
    data[field] = value
    with pytest.raises(IndexError if field == 'faces' else ValueError):
        sph_fem_heat_exchange(**data)
