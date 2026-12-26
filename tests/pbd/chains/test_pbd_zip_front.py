"""Independent arc walks and dense per-stitch projection for progressive closure, then two execution levels
against the float32 progressive stitch recurrence.
"""

import math
import re
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.chains.pbd_zip_front.reference import pbd_zip_front
from neuron_sim.pbd.chains.pbd_zip_front.reference import pbd_zip_front as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1):
    reference = np.array([[0, 0, 0], [1, 0, 0], [1, 3, 0], [0, 0, 1], [0, 2, 1],
                          [1, 2, 1], [1, 2, 4]], dtype=dtype)
    reference = np.repeat(reference[None], count, axis=0)
    reference[:, 2, 1] += np.arange(count) % 3 * .25
    reference[:, 6, 2] -= np.arange(count) % 5 * .125
    random = np.random.default_rng(79)
    position = reference / 4 + random.uniform(-.1, .1, reference.shape).astype(dtype)
    return dict(timestep=.25, position=position, velocity=random.normal(0, .1, position.shape).astype(dtype),
                acceleration=random.normal(0, .2, position.shape).astype(dtype),
                inv_mass=np.tile(np.array([1, .5, 2, 0, 1, .75, 1], dtype), (count, 1)),
                reference_position=reference, curve_a=np.array([0, 1, 1, 2]), curve_b=np.array([3, 4, 5, 6]),
                bounds=np.array([0, .125, .375, .75, 1], dtype), front=np.full(count, .625, dtype),
                compliance=np.tile(np.array([.125, .0625, 0, .25], dtype), (count, 1)),
                valid=np.ones(position.shape[:2], bool), constraint_valid=np.ones((count, 4), bool),
                reverse=False, iterations=3)


def _arc(points, curve):
    table = []
    total = 0.
    for start, end in zip(curve[:-1], curve[1:], strict=True):
        length = math.dist(points[start], points[end])
        if length:
            table.append((total, total + length, start, end))
            total += length
    return table


def _locate(table, sample):
    distance = sample * table[-1][1]
    for lower, upper, start, end in table:
        if distance <= upper:
            return (start, end), ((upper - distance) / (upper - lower), (distance - lower) / (upper - lower))
    raise AssertionError('outside arc')


def _reference(data, env, old):
    dt = data['timestep']
    position, velocity, acceleration, mass, reference, compliance = (
        data[key][env].astype(float) for key in ('position', 'velocity', 'acceleration', 'inv_mass',
                                                'reference_position', 'compliance'))
    bounds = data['bounds'].astype(float)
    valid = data['valid'][env]
    predicted = np.where(valid[:, None], position, 0.)
    dynamic = valid & (mass > 0)
    predicted[dynamic] += dt * velocity[dynamic] + dt**2 * acceleration[dynamic]
    result = predicted.copy()
    first, second = (_arc(reference, data[name]) for name in ('curve_a', 'curve_b'))
    size = len(bounds) - 1
    endpoints = np.zeros((size, 2, 2), int)
    weights = np.zeros((size, 2, 2))
    closure = np.zeros(size)
    response = np.zeros(size)
    migrated = np.zeros((size, 3))
    matrix = np.zeros((size, 2, len(valid)))
    keys = {}
    for row in range(size):
        lower, upper = bounds[row:row + 2]
        stop = min(upper, float(data['front'][env]))
        if stop <= lower or not first or not second or not data['constraint_valid'][env, row]:
            continue
        sample = (lower + upper) / 2
        left, right = _locate(first, sample), _locate(second, 1 - sample if data['reverse'] else sample)
        if not valid[[left[0], right[0]]].all():
            continue
        closure[row] = (stop - lower) / (upper - lower)
        for side, (nodes, fractions) in enumerate((left, right)):
            endpoints[row, side], weights[row, side] = nodes, fractions
            for node, fraction in zip(nodes, fractions, strict=True):
                matrix[row, side, node] += fraction
        jacobian = matrix[row, 0] - matrix[row, 1]
        response[row] = mass @ (jacobian**2)
        if response[row]:
            key = (row, data['reverse'], left, right)
            keys[row] = key
            if key in old:
                coverage, value = old[key]
                migrated[row] = value * min(1., closure[row] / coverage)
    multiplier = migrated.copy()
    for _ in range(data['iterations']):
        for row in keys:
            left, right = matrix[row] @ result
            alpha = compliance[row] / dt**2
            step = (right - left - alpha * multiplier[row]) / (response[row] + alpha)
            multiplier[row] += closure[row] * step
            for node in np.flatnonzero(dynamic):
                signed = matrix[row, 0, node] - matrix[row, 1, node]
                result[node] += mass[node] * signed * closure[row] * step
    recovered = np.zeros_like(result)
    recovered[dynamic] = (result[dynamic] - position[dynamic]) / dt
    return keys, dict(predicted_position=predicted, position=result, velocity=recovered, anchor=matrix @ result,
                      response=response, no_response=response == 0, endpoints=endpoints, weights=weights,
                      closure=closure, migrated=migrated, multiplier=multiplier)


def _reference_check(data, histories=None):
    actual = pbd_zip_front(**data)
    dtype = data['position'].dtype
    assert actual.history.reverse == data['reverse']
    new = []
    maximum = 0.
    for env in range(len(data['position'])):
        keys, expected = _reference(data, env, {} if histories is None else histories[env])
        for name, target in expected.items():
            source = actual if hasattr(actual, name) else actual.history
            value = getattr(source, name)[env]
            assert value.shape == target.shape
            if target.dtype.kind != 'f':
                np.testing.assert_array_equal(value, target, strict=True)
                continue
            assert value.dtype == dtype
            ratio = abs(value.astype(float) - target) / (16 * np.finfo(dtype).eps * (abs(target) + 1))
            assert np.all(ratio <= 1), (env, name, ratio)
            maximum = max(maximum, ratio.max(initial=0))
        inactive = expected['no_response']
        for values in (actual.migrated, actual.history.multiplier):
            np.testing.assert_array_equal(values[env, inactive], 0)
        new.append({key: (expected['closure'][row], actual.history.multiplier[env, row].astype(float))
                    for row, key in keys.items()})
    fixed = data['valid'] & (data['inv_mass'] == 0)
    assert actual.position[fixed].tobytes() == data['position'][fixed].tobytes()
    np.testing.assert_array_equal(actual.velocity[fixed | ~data['valid']], 0)
    return actual, new


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_front_sequence(dtype, count, reverse):
    data = _case(dtype, count)
    data['reverse'] = reverse
    histories = None
    for progress in (.0625, .5, 1, .8125, .25, 0, .9375):
        data['front'][:] = np.clip(progress - np.arange(count) % 4 / 64, 0, 1)
        actual, histories = _reference_check(data, histories)
        if not progress:
            np.testing.assert_array_equal(actual.position, actual.predicted_position, strict=True)
            np.testing.assert_array_equal(actual.history.closure, 0)
        data.update(position=actual.position, velocity=actual.velocity, previous=actual.history)


@pytest.mark.parametrize('iterations', [0, 1, 4])
@pytest.mark.parametrize('reverse', [False, True])
def test_shared_nodes(dtype, iterations, reverse):
    data = _case(dtype, 7)
    data.update(curve_b=np.array([0, 1, 4, 1, 6]), reverse=reverse, iterations=iterations)
    data['front'][:] = 1
    data['inv_mass'][0, :3] = 0
    data['inv_mass'][1] = 0
    data['valid'][2, 4] = False
    data['reference_position'][3, :3] = 0
    data['constraint_valid'][4, 2] = False
    data['compliance'][4, 2] = np.nan
    actual, _ = _reference_check(data)
    np.testing.assert_array_equal(actual.position[[1, 3]], actual.predicted_position[[1, 3]])


def test_partial_hard_stitch(dtype):
    data = _case(dtype)
    data.update(curve_a=np.array([0, 1]), curve_b=np.array([3, 4]), bounds=np.array([0, 1], dtype),
                compliance=np.zeros((1, 1), dtype), constraint_valid=np.ones((1, 1), bool), iterations=1)
    data['front'][:] = .25
    data['position'][:] = data['velocity'][:] = data['acceleration'][:] = 0
    data['position'][0, 3:5, 1] = 4
    data['inv_mass'][:] = 0
    data['inv_mass'][0, :2] = 1
    actual, _ = _reference_check(data)
    np.testing.assert_array_equal(actual.position[0, :2, 1], [1, 1])
    np.testing.assert_array_equal(actual.velocity[0, :2, 1], [4, 4])


@pytest.mark.parametrize('change', ['direction', 'rewire', 'material', 'disable', 'retreat'])
def test_history_identity(dtype, change):
    data = _case(dtype)
    data['front'][:] = 1
    first, histories = _reference_check(data)
    assert np.all(np.linalg.norm(first.history.multiplier, axis=-1) > 0)
    snapshot = first.history.multiplier.copy()
    data.update(previous=first.history, iterations=0)
    if change == 'direction':
        data['reverse'] = True
    elif change == 'rewire':
        data['curve_a'] = np.array([2, 1, 0])
    elif change == 'material':
        data['reference_position'][0, 6, 2] += .25
    elif change == 'disable':
        data['constraint_valid'][0, 1] = False
    else:
        data['front'][:] = .25
    second, histories = _reference_check(data, histories)
    np.testing.assert_array_equal(first.history.multiplier, snapshot)
    if change in ('disable', 'retreat'):
        np.testing.assert_array_equal(second.migrated[:, 0], snapshot[:, 0])
        data['constraint_valid'][:] = True
        data['front'][:] = 1
        data.update(previous=second.history, iterations=2)
        third, _ = _reference_check(data, histories)
        np.testing.assert_array_equal(third.migrated[second.history.closure == 0], 0)
    else:
        np.testing.assert_array_equal(second.migrated, 0)


def test_retreat_frees_tail(dtype):
    data = _case(dtype)
    data['front'][:] = 1
    first, histories = _reference_check(data)
    np.testing.assert_array_equal(first.history.endpoints[0, 1, 0], [0, 1])
    np.testing.assert_array_equal(first.history.weights[0, 1, 0], [0, 1])
    data.update(previous=first.history, position=first.position, velocity=first.velocity)
    data['front'][:] = .375
    actual, _ = _reference_check(data, histories)
    np.testing.assert_array_equal(actual.history.closure, [[1, 1, 0, 0]])
    np.testing.assert_array_equal(actual.position[:, [2, 5, 6]], actual.predicted_position[:, [2, 5, 6]])
    assert np.any(actual.position != actual.predicted_position)


def test_reference_empty(dtype):
    data = _case(dtype)
    data.update(bounds=np.zeros(1, dtype), compliance=np.empty((1, 0), dtype),
                constraint_valid=np.empty((1, 0), bool))
    actual, _ = _reference_check(data)
    np.testing.assert_array_equal(actual.position, actual.predicted_position)


@pytest.mark.parametrize('field,value', [('front', np.nan), ('front', -.1), ('front', 1.1),
                                         ('bounds', .5), ('compliance', -1)])
def test_invalid(dtype, field, value):
    data = _case(dtype)
    data[field].flat[0] = value
    with pytest.raises(ValueError):
        pbd_zip_front(**data)


def _compiled(kernel, args, folder):
    from neuronxcc.proto import ir_debug_info_pb2
    from tests.support.compiled import compile_trn2

    folder.mkdir()
    neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    queues = {}
    for path in (folder / 'sg00').glob('debug_info_asm_*.dbg'):
        info = ir_debug_info_pb2.ir_debug_info.FromString(path.read_bytes())
        queues[path.stem.removeprefix('debug_info_asm_')] = len(info.instructions)
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert re.search(r'(\d+) DGE instructions were scanned', log) is not None
    assert re.search(r'DMA Ring Spill\s*│\s*(\S+)', log) is not None
    return outputs


def _kernel_check(data, result, expected):
    from neuron_sim.pbd.chains.pbd_zip_front import kernel as device

    assert result.history.reverse == expected.history.reverse
    worst = (0., '', 0)
    for name, actual, target in zip(device.BINDING.writes, result[:-1] + result.history[1:],
                                    expected[:-1] + expected.history[1:], strict=True):
        assert actual.shape == target.shape and actual.dtype == target.dtype
        if target.dtype != np.float32:
            np.testing.assert_array_equal(actual, target, strict=True)
            continue
        ratio = abs(actual.astype(float) - target) / (16 * np.finfo(np.float32).eps * (1 + abs(target.astype(float))))
        if ratio.size:
            env = np.unravel_index(ratio.argmax(), ratio.shape)[0]
            worst = max(worst, (float(ratio.max()), name, int(env)))
            assert ratio.max() <= 1, (name, env, ratio.max(), actual[env], target[env])
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for actual, target in zip(result[:3], expected[:3], strict=True):
        assert actual[fixed].tobytes() == target[fixed].tobytes()
    silent = expected.no_response
    for actual, target in ((result.response, expected.response), (result.migrated, expected.migrated),
                           (result.history.multiplier, expected.history.multiplier)):
        assert actual[silent].tobytes() == target[silent].tobytes()
    opened = expected.history.closure == 0
    for actual in (result.history.weights, result.history.closure, result.anchor):
        np.testing.assert_array_equal(actual[opened], 0.)
    np.testing.assert_array_equal(result.position[silent.all(axis=1)], result.predicted_position[silent.all(axis=1)])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.pbd.chains.pbd_zip_front import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    kernels = {}
    calls = 0

    def execute(data):
        nonlocal calls
        expected = reference(**data)
        model, packed = device.prepare(**data)
        if model not in kernels:
            kernels[model] = device.build(model)
        assert len(kernels) == 1
        kernel = kernels[model]
        assert 0 < kernel.sbuf_peak <= 212984
        batches = []
        for args in kernel.batches(packed):
            if request.param == 'trn2':
                outputs = _compiled(kernel, args, tmp_path / str(calls))
            else:
                outputs = kernel.simulate_batch(*args)
            calls += 1
            assert len(outputs) == 11 and all(value.shape[:2] == (128, 1) for value in outputs)
            assert outputs[5].dtype == outputs[7].dtype == np.int32
            assert ((outputs[5] == 0) | (outputs[5] == 1)).all()
            batches.append(outputs)
        assert len(batches) == (packed.nenv + 127) // 128
        actual = device.unpack(batches, packed.nenv, model.count, data['reverse'])
        _kernel_check(data, actual, expected)
        return actual

    return execute


@pytest.mark.parametrize('envs,reverse,rounds', [(1, False, 3), (7, True, 0), (129, False, 2), (7, True, 4)])
def test_segments(run, envs, reverse, rounds):
    data = _case(np.float32, envs)
    data.update(reverse=reverse, iterations=rounds)
    data['front'][:] = (np.arange(envs) * 7 + 13) % 17 / 16
    data['constraint_valid'][1::5, 2] = False
    data['compliance'][1::5, 2] = np.nan
    data['valid'][3::6, 1] = False
    data['inv_mass'][~data['valid']] = np.nan
    data['position'][:, 3, 0] = -0.
    run(data)


@pytest.mark.parametrize('reverse', [False, True])
def test_shared_and_degenerate(run, reverse):
    data = _case(np.float32, 7)
    data.update(curve_b=np.array([0, 1, 4, 1, 6]), reverse=reverse)
    data['front'].fill(1)
    data['inv_mass'][0, :3] = 0
    data['inv_mass'][1] = 0
    data['valid'][2, 4] = False
    data['reference_position'][3, :3] = 0
    result = run(data)
    assert result.no_response[[1, 3]].all()
    assert (result.history.closure[1] == 1).all() and not result.history.closure[3].any()


def test_retreat_and_reclose(run):
    data = _case(np.float32, 1)
    data['bounds'] = np.linspace(0, 1, 5, dtype=np.float32)
    data['reference_position'][0, 2, 1] = 1
    data['reference_position'][0, 6, 2] = 2
    data['front'].fill(1)
    first = run(data)
    data.update(previous=first.history, position=first.position, velocity=first.velocity)
    data['front'].fill(.375)
    second = run(data)
    np.testing.assert_array_equal(second.migrated[:, 1], first.history.multiplier[:, 1] * .5)
    assert second.migrated[:, :2].any() and not second.history.multiplier[:, 2:].any()
    data.update(previous=second.history, position=second.position, velocity=second.velocity)
    data['front'].fill(1)
    third = run(data)
    assert not third.migrated[:, 2:].any()
    np.testing.assert_array_equal(third.migrated[:, :2], second.history.multiplier[:, :2])


@pytest.mark.parametrize('change', ['reverse', 'rewire', 'material', 'disable', 'bounds'])
def test_reuse(run, change):
    data = _case(np.float32)
    data['front'].fill(1)
    first = run(data)
    data['previous'] = first.history
    if change == 'reverse':
        data['reverse'] = True
    elif change == 'rewire':
        data['curve_a'] = np.array([2, 1, 1, 0])
    elif change == 'material':
        data['reference_position'][0, 6, 2] += .25
    elif change == 'disable':
        data['constraint_valid'][:, 1:] = False
    else:
        data['bounds'] = np.array([0, .25, .5, .875, 1], np.float32)
    second = run(data)
    if change == 'disable':
        np.testing.assert_array_equal(second.migrated[:, 0], first.history.multiplier[:, 0])
        assert not second.migrated[:, 1:].any()
    else:
        assert not second.migrated.any()


def test_kernel_empty(run):
    data = _case(np.float32)
    data.update(bounds=np.zeros(1, np.float32), compliance=np.empty((1, 0), np.float32),
                constraint_valid=np.empty((1, 0), bool))
    run(data)


def test_partial_hard(run):
    data = _case(np.float32)
    data.update(curve_a=np.array([0, 1]), curve_b=np.array([3, 4]), bounds=np.array([0, 1], np.float32),
                compliance=np.zeros((1, 1), np.float32), constraint_valid=np.ones((1, 1), bool), iterations=1)
    data['front'].fill(.25)
    for name in ('position', 'velocity', 'acceleration', 'inv_mass'):
        data[name].fill(0)
    data['position'][0, 3:5, 1] = 4
    data['inv_mass'][0, :2] = 1
    result = run(data)
    np.testing.assert_array_equal(result.position[0, :2, 1], [1, 1])
    np.testing.assert_array_equal(result.velocity[0, :2, 1], [4, 4])


def test_coincident_curves(run):
    data = _case(np.float32, 7)
    data['curve_b'] = data['curve_a'].copy()
    data['front'].fill(1)
    result = run(data)
    assert result.no_response.all() and (result.history.closure == 1).all()


def test_claim_each_slot(run):
    data = _case(np.float32, 7)
    data['reference_position'][:, 2, 1] = 1
    data['reference_position'][:, 6, 2] = 2
    data['front'].fill(1)
    previous = run(data).history
    previous.weights[:, 0, 0, 0] = np.nextafter(previous.weights[:, 0, 0, 0], np.float32(1))
    previous.endpoints[:, 1, 1] = previous.endpoints[:, 1, 1, ::-1]
    previous.closure[:, 2] = 0
    data['previous'] = previous
    result = run(data)
    assert not result.migrated[:, :3].any()
    np.testing.assert_array_equal(result.migrated[:, 3], previous.multiplier[:, 3])
    assert result.migrated[:, 3].any()
