"""Run the same history feedback and load checks on both execution paths.
"""

import math
from itertools import count
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream
from neuron_sim.rigid.loads.correlated_external_load.reference import LoadHistory, correlated_external_load
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, nenv=7):
    def table(values, kind=dtype):
        return np.tile(np.asarray(values, dtype=kind), (nenv, 1))

    rows = np.arange(nenv, dtype=dtype)
    return dict(
        common_sample=table([1, -2]) + rows[:, None] / 128,
        independent_sample=table([2, -1, 0.5, -0.75]) - rows[:, None] / 256,
        dt=(rows + 1) / 64, tau=1 + rows / 32,
        group_id=table([1, 1, 0, 0], int), coefficient=table([1, -0.6, 0, 0.8]),
        scale=table([0.5, 1, 0.25, 0.5]), body_id=table([1, 2, 3, 1], int),
        direction=table([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0]).reshape(nenv, 4, 3),
        local_pos=table([0, 1, 0, 0, 0, 1, 1, 0, 0, 0.25, 0, -0.5]).reshape(nenv, 4, 3),
        local=table([True, False, True, False], bool),
        xpos=table(np.arange(12) / 4).reshape(nenv, 4, 3),
        xipos=table(np.arange(12) / 8).reshape(nenv, 4, 3),
        xquat=table([1, 0, 0, 0, 0.6, 0, 0, 0.8, 0.5, 0.5, -0.5, 0.5, 0, 1, 0, 0]).reshape(nenv, 4, 4),
    )


def reference_check(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (np.abs(expected) + 1))
    assert np.max(ratio) <= 1


def _closed_form(samples, intervals):
    result = np.zeros_like(samples[0], dtype=float)
    for row, values in enumerate(intervals.T):
        for step, duration in enumerate(values):
            attenuation = math.exp(-math.fsum(values[step + 1:]))
            result[row] += attenuation * math.sqrt(-math.expm1(-2 * duration)) * samples[step][row].astype(float)
    return result


def _world_load(data, common, independent):
    result = np.zeros((*data['xpos'].shape[:2], 6))
    for row, targets in enumerate(data['body_id']):
        for slot, body in enumerate(targets):
            index = row, slot
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, data['xquat'][row, body].astype(float))
            matrix = rotation.reshape(3, 3)
            axis = data['direction'][index].astype(float)
            if data['local'][index]:
                axis = matrix @ axis
            weight = float(data['coefficient'][index])
            sample = weight * common[row, data['group_id'][index]]
            sample += math.sqrt((1 - weight) * (1 + weight)) * independent[index]
            force = sample * float(data['scale'][index]) * axis
            point = data['xpos'][row, body].astype(float) + matrix @ data['local_pos'][index]
            dx, dy, dz = point - data['xipos'][row, body]
            fx, fy, fz = force
            result[row, body] += (fx, fy, fz, dy * fz - dz * fy, dz * fx - dx * fz, dx * fy - dy * fx)
    return result


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_variable_steps_and_transport(dtype, nenv):
    data = _case(dtype, nenv)
    history = None
    intervals, shared, private = [], [], []
    for factor in [1, 0.125, 2, 0.5]:
        data['dt'] *= factor
        data['xquat'] = np.roll(data['xquat'], 1, axis=1)
        data['common_sample'] += dtype(0.25)
        data['independent_sample'] *= dtype(-0.75)
        intervals.append(data['dt'].astype(float) / data['tau'])
        shared.append(data['common_sample'].copy())
        private.append(data['independent_sample'].copy())
        common = _closed_form(shared, np.array(intervals))
        independent = _closed_form(private, np.array(intervals))
        load, history = correlated_external_load(**data, history=history)
        reference_check(history.common, common, dtype)
        reference_check(history.independent, independent, dtype)
        reference_check(load, _world_load(data, common, independent), dtype)
        assert not load[:, 0].any()


@pytest.mark.parametrize('weight', [-1, 0, 1])
def test_group_endpoints(dtype, weight):
    data = _case(dtype, 1)
    data['tau'][:] = 0
    data['body_id'][0, 3] = 0
    data['coefficient'][:] = weight
    data['scale'][:] = 1
    data['local'][:] = False
    load, history = correlated_external_load(**data)
    np.testing.assert_array_equal(history.common, [[1, -2]])
    np.testing.assert_array_equal(history.independent, [[2, -1, 0.5, -0.75]])
    expected = np.array([-2, -2, 1]) * weight if weight else [2, -1, 0.5]
    np.testing.assert_array_equal(load[0, 1:, :3], np.diag(expected))


def test_tiny_interval(dtype):
    data = _case(dtype, 1)
    data['dt'][:] = np.finfo(dtype).eps / 16
    _, history = correlated_external_load(**data)
    gain = math.sqrt(-math.expm1(-2 * float(data['dt'][0])))
    reference_check(history.common, gain * data['common_sample'].astype(float), dtype)


@pytest.mark.parametrize('paused', [True, False])
def test_reset_and_invalid_rows(dtype, paused):
    data = _case(dtype)
    previous = LoadHistory(data['common_sample'].copy(), data['independent_sample'].copy())
    for field in previous:
        field.flags.writeable = False
    if paused:
        data['dt'][:] = 0
        data['common_sample'][:] = np.nan
        data['independent_sample'][:] = np.nan
    valid = np.array([True, False, True, True, True, False, True])
    for field in data.values():
        if field.dtype.kind == 'f':
            field[~valid] = np.nan
        field.flags.writeable = False
    with np.errstate(all='raise'):
        load, history = correlated_external_load(**data, valid=valid, history=previous, reset_ids=[1, 4, 0])
    assert not load[~valid].any()
    keep = [2, 3, 6]
    fresh = [0, 4]
    states = []
    for new, old in zip(history, previous, strict=True):
        assert not np.shares_memory(new, old)
        np.testing.assert_array_equal(new[~valid], old[~valid])
        expected = old.astype(float).copy()
        expected[fresh] = 0
        if not paused:
            elapsed = data['dt'][valid].astype(float) / data['tau'][valid]
            expected[valid] *= np.exp(-elapsed[:, None])
            expected[valid] += np.sqrt(-np.expm1(-2 * elapsed[:, None])) * old[valid]
        reference_check(new, expected, dtype)
        states.append(expected[valid])
        if paused:
            assert not new[fresh].any()
            np.testing.assert_array_equal(new[keep], old[keep])
    if paused:
        assert not load[fresh].any()
    active = {name: value[valid] for name, value in data.items()}
    reference_check(load[valid], _world_load(active, *states), dtype)


def test_zero_innovations(dtype):
    data = _case(dtype)
    data['common_sample'][:] = 0
    data['independent_sample'][:] = 0
    load, history = correlated_external_load(**data)
    assert not load.any() and not history.common.any() and not history.independent.any()
    previous = LoadHistory(np.ones_like(history.common), -np.ones_like(history.independent))
    _, history = correlated_external_load(**data, history=previous)
    decay = np.exp(-data['dt'].astype(float) / data['tau'])
    reference_check(history.common, decay[:, None] * previous.common, dtype)
    reference_check(history.independent, decay[:, None] * previous.independent, dtype)


@pytest.mark.parametrize('target', [0, -1, 4, None])
def test_reference_silent_slots(dtype, target):
    data = _case(dtype)
    if target is None:
        data['scale'][:] = 0
    else:
        data['body_id'][:] = target
    data['direction'][:] = np.nan
    data['local_pos'][:] = np.nan
    data['group_id'][:] = -1
    load, history = correlated_external_load(**data)
    assert not load.any()
    assert history.common.all() and history.independent.all()


def test_stream_reordering(dtype):
    data = _case(dtype)
    ids = np.arange(7)
    _, unit, _ = env_random_stream(33, ids, ids + 1, 5, ids * 3, size=6, dtype=dtype)
    samples = (unit - dtype(0.5)) * dtype(math.sqrt(12))
    data['common_sample'], data['independent_sample'] = samples[:, :2], samples[:, 2:]
    load, history = correlated_external_load(**data)
    order = [6, 0, 4, 2, 1, 5, 3]
    shuffled, state = correlated_external_load(**{name: value[order] for name, value in data.items()})
    np.testing.assert_array_equal(shuffled, load[order])
    for new, old in zip(state, history, strict=True):
        np.testing.assert_array_equal(new, old[order])


@pytest.mark.parametrize(('field', 'bad'), [('dt', -1), ('tau', np.nan), ('coefficient', 1.01),
                                          ('group_id', -1), ('group_id', 2)])
def test_bad_parameters(field, bad):
    data = _case(np.float64)
    data[field][0] = bad
    with pytest.raises(ValueError):
        correlated_external_load(**data)


@pytest.mark.parametrize('ids', [[-1], [7]])
def test_reset_bounds(ids):
    with pytest.raises(IndexError):
        correlated_external_load(**_case(np.float64), reset_ids=ids)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path):
    from nki import _config

    from neuron_sim.rigid.loads.correlated_external_load import kernel as device
    from neuron_sim.runtime import conv as _conv

    if request.param == 'nki':
        return device.correlated_external_load

    compile_trn2 = compiled_support.namespace()['compile_trn2']
    launches = count()

    def compiled(**case):
        model, data = device.bind(**case)
        kernel = device.build(model)

        def launch(*args):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert report['instructions']['DMA'] == kernel.instructions['DMA']
            for output, name in zip(outputs, kernel.writes, strict=True):
                assert output.dtype == np.float32
                assert output.shape == (128, 1, getattr(data, name).shape[1], 6 if name == 'load' else 1)
            return outputs

        with patch.object(kernel, 'simulate_batch', side_effect=launch) as calls:
            result = kernel.simulate(data)
        assert calls.call_count == (data.nenv + 127) // 128
        return result.load, device.LoadHistory(result.common, result.independent)

    return compiled


def kernel_check(actual, expected, name):
    assert actual.dtype == expected.dtype == np.float32 and actual.shape == expected.shape
    error = abs(actual.astype(float) - expected)
    ratio = error / (16 * np.finfo(np.float32).eps * (abs(expected.astype(float)) + 1))
    assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape), ratio.max())


def _step(run, case, histories=(None, None)):
    expected, reference = correlated_external_load(**case, history=histories[0])
    load, state = run(**case, history=histories[1])
    valid = case.get('valid', np.ones(len(load), bool))
    exact = ~valid | (case['dt'] == 0) | (case['tau'] == 0)
    for name in ('common', 'independent'):
        actual, target = getattr(state, name), getattr(reference, name)
        kernel_check(actual, target, name)
        if histories[1] is None:
            np.testing.assert_array_equal(actual[exact], target[exact])
        else:
            hold = ~valid | (case['dt'] == 0)
            reset = np.zeros(len(load), bool)
            reset[list(case.get('reset_ids', ()))] = True
            keep = hold & ~(valid & reset)
            np.testing.assert_array_equal(actual[keep], getattr(histories[1], name)[keep])
            np.testing.assert_array_equal(actual[exact & ~keep], target[exact & ~keep])
    kernel_check(load, expected, 'load')
    np.testing.assert_array_equal(load[:, 0], 0)
    np.testing.assert_array_equal(load[~valid], 0)
    return load, (reference, state)


def _single():
    case = _case(np.float32, 1)
    for name in ('group_id', 'body_id', 'independent_sample', 'coefficient', 'scale', 'direction',
                 'local_pos', 'local'):
        case[name] = case[name][:, :1].copy()
    for name in ('xpos', 'xipos', 'xquat', 'local', 'local_pos', 'group_id', 'tau', 'independent_sample'):
        case[name].fill(0)
    case['xquat'][:, :, 0] = 1
    case['scale'][:] = case['dt'][:] = 1
    case['common_sample'][:] = [2, 3]
    previous = LoadHistory(np.array([[5, 7]], np.float32), np.zeros((1, 1), np.float32))
    return case, (previous, previous)


@pytest.mark.simulator
def test_unselected_history(run):
    case, histories = _single()
    load, histories = _step(run, case, histories)
    np.testing.assert_array_equal(histories[1].common, [[2, 3]])
    np.testing.assert_array_equal(load[0, 1], [2, 0, 0, 0, 0, 0])
    case['group_id'][:] = 1
    case['dt'][:] = 0
    case['common_sample'][:] = -13
    load, _ = _step(run, case, histories)
    np.testing.assert_array_equal(load[0, 1], [3, 0, 0, 0, 0, 0])


@pytest.mark.simulator
@pytest.mark.parametrize('target', [None, 0, -3, 4])
def test_kernel_silent_slots(run, target):
    case = _case(np.float32)
    if target is None:
        case['scale'].fill(0)
    else:
        case['body_id'].fill(target)
    case['group_id'].fill(-1)
    for name in ('direction', 'local_pos', 'coefficient'):
        case[name].fill(np.nan)
    load, (_, history) = _step(run, case)
    np.testing.assert_array_equal(load, 0)
    assert history.common.all() and history.independent.all()


@pytest.mark.simulator
def test_switching_variable_steps(run):
    case = _case(np.float32)
    histories = None, None
    for frame, step in enumerate((0.5, 0.03, 1.25, 0.125)):
        case['group_id'][:] = (np.arange(7)[:, None] + frame) % 2
        case['common_sample'] += np.float32(0.125)
        case['dt'][:] = step
        case['xquat'] = np.roll(case['xquat'], 1, axis=1)
        _, histories = _step(run, case, histories)


@pytest.mark.simulator
@pytest.mark.parametrize('paused', [False, True])
def test_partial_reset_invalid(run, paused):
    case = _case(np.float32)
    previous = LoadHistory(case['common_sample'].copy(), case['independent_sample'].copy())
    valid = np.array([True, False, True, False, True, True, True])
    if paused:
        case['dt'].fill(0)
    for array in case.values():
        if array.dtype.kind == 'f':
            array[~valid] = np.nan
    case.update(valid=valid, reset_ids=[0, 1, 4])
    load, _ = _step(run, case, (previous, previous))
    if paused:
        np.testing.assert_array_equal(load[[0, 4]], 0)


@pytest.mark.simulator
def test_mixed_tail(run):
    case = _case(np.float32, 129)
    rows = np.arange(129)
    case['group_id'] ^= rows[:, None] % 2
    case['body_id'] = (case['body_id'] + rows[:, None]) % 5
    case['body_id'][128, 0] = 2
    case['dt'][::5] = 0
    case['tau'][::3] = 0
    case['scale'][::7, 1] = 0
    case.update(valid=rows % 11 != 0, reset_ids=[0, 5, 33, 127, 128])
    previous = LoadHistory(-case['common_sample'], -case['independent_sample'])
    load, _ = _step(run, case, (previous, previous))
    assert load[128].any()


@pytest.mark.simulator
def test_overlapping_eccentric_slots(run):
    case = _case(np.float32)
    case['body_id'][:] = [1, 1, 2, 1]
    case['group_id'][:] = [1, 1, 1, 0]
    case['coefficient'][:] = [-1, 1, 0, -0.5]
    case['tau'].fill(0)
    load, _ = _step(run, case)
    assert load[:, 1, 3:].any()


@pytest.mark.simulator
def test_three_groups_and_wide_targets(run):
    case = _case(np.float32)
    rng = np.random.default_rng(117)
    case['common_sample'] = rng.uniform(-1, 1, (7, 3)).astype(np.float32)
    case['group_id'] = rng.integers(0, 3, (7, 4))
    case['body_id'][:, 1] = 1 - 2**32
    case['body_id'][:, 2] = 2 + 2**32
    case['direction'] = rng.uniform(-1, 1, (7, 4, 3)).astype(np.float32)
    case['local_pos'] = rng.uniform(-1, 1, (7, 4, 3)).astype(np.float32)
    case['local'] = rng.random((7, 4)) > 0.5
    load, _ = _step(run, case)
    np.testing.assert_array_equal(load[:, 2:], 0)


@pytest.mark.simulator
def test_tiny_and_long_intervals(run):
    case = _case(np.float32)
    case['dt'][:] = [2.**-27, 1.e-5, 0.1, 1., 4., 10., 100.]
    case['tau'].fill(1)
    _step(run, case)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['freeze', 'omit_common', 'wrong_point'])
def test_nki_detect_fault(monkeypatch, fault):
    from neuron_sim.rigid.loads.correlated_external_load import kernel as device

    original = device.emit

    def altered(cx, model):
        fields = cx.fields
        old = fields['common']
        if fault == 'omit_common':
            fields['coefficient'] = cx.binary('fill', fields['coefficient'], 0.)
        if fault == 'wrong_point':
            fields['local_pos'] = fields['direction']
        original(cx, model)
        if fault == 'freeze':
            cx.issue('copy', fields['common'].rows(1, 1), old.rows(1, 1))

    monkeypatch.setattr(device, 'emit', altered)
    check = test_overlapping_eccentric_slots if fault == 'wrong_point' else test_unselected_history
    with pytest.raises(AssertionError, match='common' if fault == 'freeze' else 'load'):
        check(device.correlated_external_load)
