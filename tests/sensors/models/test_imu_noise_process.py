"""Closed-form and scalar checks of six-axis sample consumption and scaling.

Compare independent histories on NKI and a replayed trn2 program.
"""

import math
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.sensors.models.imu_noise_process.reference import imu_noise_process
from neuron_sim.types import Model, Option
from tests.render.export.test_render_basis_exchange import compile_replay


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def frame(dtype, count=1):
    ones = np.ones((count, 6), dtype)
    return dict(ideal=np.zeros_like(ones), bias=np.zeros_like(ones), white_sample=ones.copy(),
                walk_sample=ones.copy(), dt=np.ones(count, dtype), density=np.ones(6, dtype),
                walk_scale=np.ones(6, dtype), mixing=np.eye(6, dtype=dtype), paused=np.zeros(count, bool),
                valid=np.ones(count, bool), reset=np.zeros(count, bool))


def test_reference_time_scaling(dtype):
    inputs = frame(dtype, 3)
    inputs['dt'][:] = [1 / 16, 1, 4]
    reading, bias, white, walk = imu_noise_process(**inputs)
    np.testing.assert_array_equal(bias, np.repeat([[0.25], [1], [2]], 6, axis=1))
    np.testing.assert_array_equal(reading - bias, np.repeat([[4], [1], [0.5]], 6, axis=1))
    assert white.all() and walk.all()


def test_shared_axis_sources(dtype):
    inputs = frame(dtype)
    inputs['mixing'][0, 5] = -2
    inputs['mixing'][3, 0] = 3
    inputs['white_sample'][:] = [2, 0, 0, 0, 0, 1]
    inputs['walk_sample'][:] = [-1, 0, 0, 0, 0, 2]
    inputs['density'][:] = [1, 2, 3, 4, 5, 6]
    inputs['walk_scale'][:] = [2, 1, 1, 0.5, 1, 3]
    result = imu_noise_process(**inputs)
    np.testing.assert_array_equal(result.bias, [[-10, 0, 0, -1.5, 0, 6]])
    np.testing.assert_array_equal(result.reading, [[-10, 0, 0, 22.5, 0, 12]])


def test_zero_strength_keeps_history(dtype):
    inputs = frame(dtype)
    inputs['bias'][:] = np.arange(6)
    inputs['ideal'][:] = 7
    inputs['density'][:] = inputs['walk_scale'][:] = 0
    result = imu_noise_process(**inputs)
    np.testing.assert_array_equal(result.bias, inputs['bias'], strict=True)
    np.testing.assert_array_equal(result.reading, inputs['ideal'] + inputs['bias'], strict=True)
    assert result.white_consumed[0] and result.walk_consumed[0]


def test_drop_pause_reset_and_resume(dtype):
    inputs = frame(dtype, 6)
    inputs['bias'][:] = 5
    inputs['paused'][:] = [False, True, False] * 2
    inputs['valid'][:] = [False, True, True, False, False, True]
    inputs['reset'][3:] = True
    inputs['dt'][1] = 0
    inputs['ideal'][[0, 1, 3, 4]] = np.nan
    inputs['white_sample'][[0, 1, 3, 4]] = np.inf
    inputs['walk_sample'][[1, 4]] = np.nan
    with np.errstate(all='raise'):
        result = imu_noise_process(**inputs)
    np.testing.assert_array_equal(result.white_consumed, [False, False, True, False, False, True], strict=True)
    np.testing.assert_array_equal(result.walk_consumed, [True, False, True, True, False, True], strict=True)
    np.testing.assert_array_equal(result.bias, np.repeat([[6], [5], [6], [1], [0], [1]], 6, axis=1))
    np.testing.assert_array_equal(result.reading, np.repeat([[0], [0], [7], [0], [0], [2]], 6, axis=1))
    resumed = frame(dtype, 6)
    resumed['bias'] = result.bias
    np.testing.assert_array_equal(imu_noise_process(**resumed).reading,
                                  np.repeat([[8], [7], [8], [3], [2], [3]], 6, axis=1))


def reference(inputs):
    data = {key: value.astype(np.float64) for key, value in inputs.items() if value.dtype != bool}
    history = data['bias'].copy()
    reading = np.zeros_like(history)
    white = np.zeros(len(history), bool)
    walk = np.zeros_like(white)
    for env in range(len(history)):
        if inputs['reset'][env]:
            history[env] = 0
        if inputs['paused'][env]:
            continue
        walk[env] = True
        white[env] = inputs['valid'][env]
        root = math.sqrt(data['dt'][env])
        for axis, row in enumerate(data['mixing']):
            drift = sum(weight * value for weight, value in zip(row, data['walk_sample'][env], strict=True))
            history[env, axis] += drift * data['walk_scale'][axis] * root
            if white[env]:
                noise = sum(weight * value for weight, value in zip(row, data['white_sample'][env], strict=True))
                signal = data['ideal'][env, axis] + history[env, axis]
                reading[env, axis] = signal + noise * data['density'][axis] / root
    return reading, history, white, walk


@pytest.mark.parametrize('count', [1, 7, 129])
def test_matrix_sequence(dtype, count):
    rng = np.random.default_rng(570)
    inputs = frame(dtype, count)
    inputs['mixing'] += rng.uniform(-0.5, 0.5, (6, 6)).astype(dtype)
    inputs['density'][:] = rng.uniform(0, 0.2, 6)
    inputs['walk_scale'][:] = rng.uniform(0, 0.5, 6)
    inputs['bias'][:] = rng.normal(size=(count, 6))
    maxima = np.zeros(2)
    for step in range(5):
        for name in ('ideal', 'white_sample', 'walk_sample'):
            inputs[name][:] = rng.normal(size=(count, 6))
        inputs['dt'][:] = rng.uniform(0.002, 1.5, count)
        order = rng.permutation(count)
        inputs['bias'] = inputs['bias'][order]
        inputs['paused'][:] = (order + step) % 7 == 3
        inputs['reset'][:] = (order + step) % 5 == 2
        inputs['valid'][:] = (order + step) % 4 != 1
        expected = reference(inputs)
        saved = {key: value.copy() for key, value in inputs.items()}
        result = imu_noise_process(**inputs)
        for key, value in saved.items():
            np.testing.assert_array_equal(inputs[key], value, strict=True)
        for index, (actual, target) in enumerate(zip(result, expected, strict=True)):
            if index >= 2:
                np.testing.assert_array_equal(actual, target, strict=True)
                continue
            assert actual.dtype == dtype and actual.shape == target.shape
            inactive = ~expected[index + 2]
            np.testing.assert_array_equal(actual[inactive], target[inactive])
            if dtype == np.float64:
                np.testing.assert_array_equal(actual, target)
            else:
                ratio = abs(actual - target) / (16 * np.finfo(dtype).eps * (abs(target) + 1))
                assert np.all(ratio <= 1)
                maxima[index] = max(maxima[index], ratio.max())
        inputs['bias'] = result.bias


@pytest.mark.parametrize(('name', 'bad'), [
    ('ideal', np.zeros((1, 5))), ('ideal', np.zeros((1, 6), int)), ('bias', np.zeros(6)),
    ('walk_sample', np.ones((1, 6), np.float32)), ('white_sample', np.full((1, 6), np.nan)),
    ('dt', np.array([0.])), ('dt', np.array([-1.])), ('dt', np.array([np.inf])), ('dt', np.ones((1, 1))),
    ('density', -np.ones(6)), ('walk_scale', -np.ones(6)), ('density', np.full(6, np.nan)),
    ('walk_scale', np.ones(1)), ('mixing', np.eye(5)), ('mixing', np.full((6, 6), np.inf)),
    ('paused', np.ones(1)), ('valid', np.ones((1, 1), bool)), ('reset', np.zeros(1, int)),
])
def test_bad_input(name, bad):
    inputs = frame(np.float64)
    inputs[name] = bad
    with pytest.raises(ValueError):
        imu_noise_process(**inputs)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.models.imu_noise_process import kernel as device
    from tests.support import kernel_contract_checks as _testing

    model = Model(Option(), {}, {}, {}, np.float32)
    kernel = device.build(model)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    if request.param == 'trn2':
        initial = frame(np.float32)
        outputs, launch = compile_replay(kernel, device.bind(**initial), tmp_path_factory.mktemp('imu'))
        for output, expected in zip(outputs, imu_noise_process(**initial), strict=True):
            np.testing.assert_array_equal(output[0].reshape(expected.shape), expected)
    else:
        launch = kernel.simulate_batch

    def checked_batch(*inputs):
        outputs = launch(*inputs)
        for mask in outputs[2:]:
            assert mask.dtype == np.int32 and np.isin(mask, [0, 1]).all()
        return outputs

    def execute(args):
        data = device.bind(**args)
        with patch.object(kernel, 'simulate_batch', side_effect=checked_batch) as batches:
            if request.param == 'trn2':
                return kernel.simulate(data)
            with _testing.simulator_only():
                result, info = _conv.run_segment(model, data, device.BINDING.segment)
            assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('imu_noise_process', 'kernel')
            assert batches.call_count == (data.nenv + 127) // 128
            return result

    return execute


def compare(actual, expected):
    for name in ('walk_consumed', 'white_consumed'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True)
    for name in ('bias', 'reading'):
        value = getattr(actual, name)
        target = getattr(expected, name)
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        reference = target.astype(np.float64)
        error = np.abs(value - reference)
        ratio = error / (16 * float(np.finfo(np.float32).eps) * (1 + np.abs(reference)))
        assert ratio.max() <= 1
    assert actual.reading[~expected.white_consumed].view(np.uint32).sum() == 0


def test_kernel_time_scaling(run):
    args = frame(np.float32, 3)
    args['dt'][:] = [1 / 16, 1, 4]
    result = run(args)
    compare(result, imu_noise_process(**args))
    np.testing.assert_array_equal(result.bias, np.repeat([[0.25], [1], [2]], 6, axis=1))
    np.testing.assert_array_equal(result.reading, np.repeat([[4.25], [2], [2.5]], 6, axis=1))


@pytest.mark.parametrize('count', [1, 7, 129, 2049])
def test_dense_mixing(run, count):
    rng = np.random.default_rng(985 + count)
    args = frame(np.float32, count)
    for name in ('ideal', 'bias', 'white_sample', 'walk_sample', 'mixing'):
        args[name][:] = rng.standard_normal(args[name].shape, dtype=np.float32)
    args['dt'][:] = rng.uniform(0.001, 0.5, count)
    args['density'][:] = [0.01, 0, 0.02, 0.08, 0.03, 0.05]
    args['walk_scale'][:] = [0.2, 0.3, 0, 0.1, 0.5, 0.4]
    expected = imu_noise_process(**args)
    compare(run(args), expected)


def test_zero_strength(run):
    args = frame(np.float32, 7)
    args['bias'][:] = np.arange(42).reshape(7, 6)
    args['density'].fill(0)
    args['walk_scale'].fill(0)
    args['reset'][1] = True
    expected = imu_noise_process(**args)
    result = run(args)
    compare(result, expected)
    np.testing.assert_array_equal(result.bias.view(np.uint32), expected.bias.view(np.uint32))
    assert result.white_consumed.all() and result.walk_consumed.all()


@pytest.mark.parametrize('count', [7, 129])
def test_pause_drop_reset_resume(run, count):
    rows = np.arange(count)
    rng = np.random.default_rng(910)
    history = rng.standard_normal((count, 6), dtype=np.float32)
    reference = history.copy()
    for step in range(4):
        args = frame(np.float32, count)
        args['bias'] = history.copy()
        args['paused'] = (rows + step) % 4 == 0
        args['valid'] = (rows + step) % 4 != 1
        args['reset'] = (rows + 2 * step) % 7 == 0
        args['dt'][:] = 0.03 * (1 + (rows + step) % 9)
        args['dt'][args['paused']] = 0
        args['mixing'][0, 5] = -0.5 * (step + 1)
        args['mixing'][4, 2] = 0.375
        for name in ('ideal', 'walk_sample', 'white_sample'):
            args[name][:] = rng.standard_normal(history.shape, dtype=np.float32)
        unused = args['paused'] | ~args['valid']
        args['white_sample'][unused] = np.inf
        args['ideal'][unused] = np.nan
        args['walk_sample'][args['paused']] = np.nan
        args['bias'][args['reset']] = np.nan
        previous = args['bias'].copy()
        expected = imu_noise_process(**{**args, 'bias': reference})
        result = run(args)
        compare(result, expected)
        assert args['bias'].tobytes() == previous.tobytes()
        previous[args['reset']] = 0
        assert result.bias[args['paused']].tobytes() == previous[args['paused']].tobytes()
        history, reference = result.bias, expected.bias
