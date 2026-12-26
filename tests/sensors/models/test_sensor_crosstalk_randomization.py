"""Hand calculations and independent matrix products for sensor mixing.

Exercise both NKI execution levels against the reference float32 frame.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.sensors.models.sensor_crosstalk_randomization.reference import sensor_crosstalk_randomization as mix
from neuron_sim.sensors.models.sensor_crosstalk_randomization.reference import sensor_crosstalk_randomization as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def frame(dtype, count=1):
    return dict(observation=np.tile(np.array([4, 2, -8], dtype), (count, 1)),
                groups=np.array([[-1, 0, -1], [-1, -1, 1], [2, -1, -1]]),
                limits=np.array([[0, 1], [-0.5, 0], [0.25, 0.25]], dtype),
                samples=np.full((count, 3), 0.5, dtype), bounds=np.tile(np.array([-20, 20], dtype), (3, 1)))


def test_reference_identity_without_groups(dtype):
    inputs = frame(dtype)
    inputs.update(groups=np.full((3, 3), -1), samples=np.empty((1, 0), dtype), limits=np.empty((0, 2), dtype))
    reading, sat, good, matrix, gains = mix(**inputs)
    np.testing.assert_array_equal(reading, inputs['observation'], strict=True)
    np.testing.assert_array_equal(matrix, np.eye(3, dtype=dtype)[None], strict=True)
    assert good.all() and not sat.any() and gains.shape == (1, 0)


def test_cycle_uses_original_frame(dtype):
    inputs = frame(dtype)
    for array in inputs.values():
        array.flags.writeable = False
    reading, sat, good, matrix, gains = mix(**inputs)
    np.testing.assert_array_equal(matrix[0], [[1, 0.5, 0], [0, 1, -0.25], [0.25, 0, 1]])
    np.testing.assert_array_equal(gains, [[0.5, -0.25, 0.25]])
    np.testing.assert_array_equal(reading, [[5, 4, -7]])
    assert good.all() and not sat.any()


def test_asymmetric_basis(dtype):
    inputs = frame(dtype, 3)
    inputs['observation'] = np.eye(3, dtype=dtype)
    inputs['groups'][2, 1] = 0
    reading, *_ = mix(**inputs, enabled=np.tril(np.ones((3, 3), bool), -1))
    np.testing.assert_array_equal(reading, [[1, 0, 0.25], [0, 1, 0.5], [0, 0, 1]])


def test_clip_after_product(dtype):
    inputs = frame(dtype)
    inputs['bounds'][:] = [[-2, 3], [4, 9], [-6, 0]]
    reading, sat, good, *_ = mix(**inputs)
    np.testing.assert_array_equal(reading, [[3, 4, -6]])
    np.testing.assert_array_equal(sat, [[True, False, True]])
    assert good.all()


@pytest.mark.parametrize('missing', [np.nan, np.inf, -np.inf, 15])
def test_direct_dependencies_only(dtype, missing):
    inputs = frame(dtype, 3)
    inputs['observation'][:, 1] = missing
    inputs['bounds'][1] = [1, 3]
    valid = np.ones((3, 3), bool)
    valid[:, 1] = not np.isfinite(missing)
    enabled = np.ones((3, 3, 3), bool)
    enabled[1, 0, 1] = False
    inputs['samples'][2, 0] = 0
    reading, sat, good, *_ = mix(**inputs, valid=valid, enabled=enabled)
    np.testing.assert_array_equal(good, [[False, False, True], [True, False, True], [True, False, True]])
    np.testing.assert_array_equal(reading, [[0, 0, -7], [4, 0, -7], [4, 0, -7]])
    assert not sat.any()


def test_overflow_is_local(dtype):
    inputs = frame(dtype)
    inputs['observation'][0, :2] = np.finfo(dtype).max
    with np.errstate(all='raise'):
        reading, sat, good, *_ = mix(**inputs)
    np.testing.assert_array_equal(good, [[False, True, True]])
    np.testing.assert_array_equal(sat, [[False, True, True]])
    np.testing.assert_array_equal(reading, [[0, 20, 20]])


def test_partial_redraw_shared_links(dtype):
    inputs = frame(dtype, 2)
    inputs['groups'][2, 1] = 0
    state = mix(**inputs)[-1]
    state.flags.writeable = False
    inputs['samples'][:] = [[1, np.nan, np.nan], [np.nan, 0, np.nan]]
    result = mix(**inputs, state=state, resample=np.isfinite(inputs['samples']))
    reading, _, _, matrix, gains = result
    np.testing.assert_array_equal(gains, [[1, -0.25, 0.25], [0.5, -0.5, 0.25]])
    np.testing.assert_array_equal(matrix[:, [0, 2], 1], [[1, 1], [0.5, 0.5]])
    np.testing.assert_array_equal(reading, [[6, 4, -5], [5, 6, -6]])
    assert not np.shares_memory(gains, state)
    held = mix(**inputs, state=gains, resample=np.zeros_like(gains, bool))
    for actual, expected in zip(held, result, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)


def test_matrix_product_and_tail(dtype):
    rng = np.random.default_rng(83)
    inputs = frame(dtype, 129)
    inputs['groups'] = np.array([[-1, 0, 1], [2, -1, 0], [1, 2, -1]])
    inputs['bounds'][:] = [[-1.125, 2.25], [-3.25, 1.125], [-2.125, 3.25]]
    inputs['enabled'] = rng.random((129, 3, 3)) > 0.2
    inputs['observation'] = rng.uniform(-5, 5, (129, 3)).astype(dtype)
    inputs['samples'] = rng.random((129, 3)).astype(dtype)
    if dtype == np.float64:
        for key in ('observation', 'samples'):
            inputs[key] = np.round(inputs[key] * 65536) / 65536
    else:
        inputs['limits'][:] = [[-0.33, 0.71], [-0.62, -0.17], [0.11, 0.47]]

    expected = np.empty((129, 3))
    gains = np.empty((129, 3))
    matrices = np.empty((129, 3, 3))
    saturation = np.zeros((129, 3), bool)
    near = 0
    for env, raw in enumerate(inputs['observation'].astype(float)):
        for group, (low, high) in enumerate(inputs['limits'].astype(float)):
            gains[env, group] = low + (high - low) * float(inputs['samples'][env, group])
        matrix = np.eye(3)
        for dest, source in np.ndindex(3, 3):
            if dest != source and inputs['enabled'][env, dest, source]:
                matrix[dest, source] = gains[env, inputs['groups'][dest, source]]
        matrices[env] = matrix
        for channel, value in enumerate(matrix @ raw):
            low, high = inputs['bounds'][channel].astype(float)
            expected[env, channel] = min(high, max(low, value))
            saturation[env, channel] = not low <= value <= high
            near += int(any(abs(value - edge) < 16 * np.finfo(np.float32).eps * (abs(edge) + 1)
                            for edge in (low, high)))

    result = mix(**inputs)
    reading, sat, good, matrix, state = result
    np.testing.assert_array_equal(sat, saturation, strict=True)
    np.testing.assert_array_equal(good, np.ones_like(saturation), strict=True)
    checks = [('reading', reading, expected), ('matrix', matrix, matrices), ('state', state, gains)]
    for _name, actual, ref in checks:
        assert actual.dtype == dtype and actual.shape == ref.shape
        if dtype == np.float64:
            np.testing.assert_array_equal(actual, ref, strict=True)
        else:
            ratio = np.abs(actual - ref) / (16 * np.finfo(np.float32).eps * (np.abs(ref) + 1))
            assert ratio.max() <= 1 and near == 0
    order = np.roll(np.arange(129), 1)
    for key in ('observation', 'samples', 'enabled'):
        inputs[key] = inputs[key][order]
    for actual, original in zip(mix(**inputs), result, strict=True):
        np.testing.assert_array_equal(actual, original[order], strict=True)
    inputs['samples'].fill(np.nan)
    inputs['samples'][0, 0] = 1
    changed = mix(**inputs, state=state[order], resample=np.isfinite(inputs['samples']))
    for actual, original in zip(changed, result, strict=True):
        np.testing.assert_array_equal(actual[1:], original[:-1], strict=True)
    assert changed[-1][0, 0] == inputs['limits'][0, 1] != state[-1, 0]
    np.testing.assert_array_equal(changed[-1][0, 1:], state[-1, 1:], strict=True)


def test_reject_bad_parameters(dtype):
    inputs = frame(dtype)
    with pytest.raises(ValueError, match='state'):
        mix(**inputs, resample=np.zeros((1, 3), bool))
    inputs['samples'][0, 0] = 1.1
    with pytest.raises(ValueError, match='samples'):
        mix(**inputs)
    inputs['groups'][1, 0] = 3
    with pytest.raises(ValueError, match='indices'):
        mix(**inputs)


def _frame(nenv=1):
    return dict(observation=np.tile(np.array([4, 2, -8], np.float32), (nenv, 1)),
                groups=np.array([[-1, 0, -1], [-1, -1, 1], [2, -1, -1]]),
                limits=np.array([[0, 1], [-.5, 0], [.25, .25]], np.float32),
                samples=np.full((nenv, 3), .5, np.float32), bounds=np.tile(np.array([-20, 20], np.float32), (3, 1)))


def _check(actual, case):
    from neuron_sim.sensors.models.sensor_crosstalk_randomization import kernel

    expected = reference(**case)
    for name, value, target in zip(kernel.BINDING.writes, actual, expected, strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype
        if target.dtype == bool:
            np.testing.assert_array_equal(value, target)
            continue
        assert np.isfinite(value).all()
        error = np.abs(value.astype(np.float64) - target)
        ratio = error / ((np.abs(target.astype(np.float64)) + 1) * (16 * np.finfo(np.float32).eps))
        assert (ratio <= 1).all(), name
    reading, saturated, good, matrix, gains = actual
    np.testing.assert_array_equal(reading[~good | saturated], expected[0][~good | saturated])
    np.testing.assert_array_equal(matrix[expected[3] == 0], 0)
    np.testing.assert_array_equal(matrix.diagonal(axis1=1, axis2=2), 1)
    selected = case.get('resample', np.ones_like(gains, bool))
    assert gains[~selected].tobytes() == expected[4][~selected].tobytes()
    fixed = (case['limits'][:, 0] == case['limits'][:, 1]) | (case['samples'] == 0) | (case['samples'] == 1)
    np.testing.assert_array_equal(gains[fixed], expected[4][fixed])


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory, monkeypatch):
    import nki
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.models.sensor_crosstalk_randomization import kernel

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    model = None

    def launch(case):
        nonlocal model
        before = {key: array.tobytes() for key, array in case.items()}
        dimensions, data = kernel.bind(**case)
        if model is None:
            model = dimensions
        assert dimensions.sizes == model.sizes
        np.testing.assert_array_equal(dimensions.groups, model.groups)
        leaf = kernel.build(model)
        assert leaf is kernel.build(model) and 0 < leaf.sbuf_peak <= _conv.CAPACITY
        batches = (data.nenv + 127) // 128
        if request.param == 'nki':
            with patch.object(nki, 'simulate', wraps=nki.simulate) as simulator:
                result, info = _conv.run_segment(model, data, kernel.BINDING.segment)
            assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('sensor_crosstalk_randomization', 'kernel')
            assert simulator.call_count == batches
            assert all(call.args == (leaf.function,) for call in simulator.call_args_list)
            assert info['instructions']['Vector'] == batches * leaf.instructions['Vector'] > 0
        else:
            compile_trn2 = compiled_support.namespace()['compile_trn2']

            def compiled(*args):
                folder = tmp_path_factory.mktemp('crosstalk')
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    neff, outputs = compile_trn2(leaf.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
                assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
                report = resources(folder)
                assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
                assert report['instructions']['Vector'] > 0 and report['instructions']['DMA'] > 0
                for mask in outputs[1:3]:
                    assert mask.dtype == np.int32 and np.isin(mask, [0, 1]).all()
                return outputs

            with patch.object(leaf, 'simulate_batch', side_effect=compiled) as execute:
                result = leaf.simulate(data)
            assert execute.call_count == batches
        assert before == {key: array.tobytes() for key, array in case.items()}
        actual = tuple(getattr(result, name) for name in kernel.BINDING.writes)
        _check(actual, case)
        return actual

    return launch


@pytest.mark.simulator
def test_cycle(run):
    case = _frame()
    for array in case.values():
        array.flags.writeable = False
    np.testing.assert_array_equal(run(case)[0], [[5, 4, -7]])


@pytest.mark.simulator
def test_strict_saturation(run):
    case = _frame(3)
    case['bounds'][:] = [[-1, 5], [4, 7], [-7, 0]]
    case['observation'][1:] = [[6, 1, -10], [-6, 9, 7]]
    _, saturated, *_ = run(case)
    assert not saturated[0].any() and saturated[2].all()


@pytest.mark.simulator
def test_invalid_sources(run):
    case = _frame(7)
    case['observation'][:3, 1] = [np.nan, np.inf, -np.inf]
    case['valid'] = np.ones((7, 3), bool)
    case['valid'][3:6, 1] = False
    case['enabled'] = np.ones((7, 3, 3), bool)
    case['enabled'][1::3, 0, 1] = False
    case['samples'][2::3, 0] = 0
    case['bounds'][1] = [2, 3]
    _, sat, good, *_ = run(case)
    assert good[:, 0].tolist() == [False, True, True, False, True, True, True]
    assert good[:, 2].all() and not sat[:6, 1].any()


@pytest.mark.simulator
def test_overflow(run):
    case = _frame(2)
    case['observation'][0, :2] = np.finfo(np.float32).max
    with np.errstate(over='ignore', invalid='ignore'):
        _, _, good, *_ = run(case)
    assert good.tolist() == [[False, True, True], [True, True, True]]


@pytest.mark.simulator
def test_shared_redraw_and_hold(run):
    case = _frame(2)
    case['groups'][2, 1] = 0
    case['state'] = run(case)[-1]
    case['samples'][:] = [[1, np.nan, np.inf], [np.nan, 0, np.nan]]
    case['resample'] = np.isfinite(case['samples'])
    case['state'][case['resample']] = np.nan
    *_, matrix, gains = run(case)
    np.testing.assert_array_equal(matrix[:, [0, 2], 1], [[1, 1], [.5, .5]])
    case.update(state=gains, enabled=np.zeros((3, 3), bool))
    case['resample'][:] = False
    case['samples'][:] = np.nan
    reading, *_, held = run(case)
    np.testing.assert_array_equal(reading, case['observation'])
    assert held.tobytes() == gains.tobytes()


@pytest.mark.simulator
def test_tail(run):
    rng = np.random.default_rng(183)
    case = _frame(129)
    case['groups'][:] = [[-1, 0, 1], [2, -1, 0], [1, 2, -1]]
    case['limits'][:] = [[-.33, .71], [-.62, -.17], [.11, .47]]
    case['bounds'][:] = [[-1, 2], [-3, 1], [-2, 3]]
    case['samples'][:] = rng.random((129, 3))
    case['observation'][:] = rng.uniform(-5, 5, (129, 3))
    case['enabled'] = rng.random((129, 3, 3)) > .2
    case['valid'] = rng.random((129, 3)) > .05
    gains = run(case)[-1]
    assert not np.array_equal(gains[128], gains[0])


@pytest.mark.simulator
def test_wide_cancellation(run):
    groups = np.full((17, 17), -1)
    groups[0, 1:] = 0
    case = dict(groups=groups, limits=np.array([[1, 1]], np.float32), samples=np.zeros((2, 1), np.float32),
                bounds=np.tile(np.array([-20, 20], np.float32), (17, 1)), observation=np.ones((2, 17), np.float32))
    case['observation'][0, [0, 2]] = [2**26, -2**26]
    case['observation'][1, [0, 8]] = [2**26, -2**26]
    run(case)


@pytest.mark.simulator
def test_kernel_identity_without_groups(run):
    case = _frame(5)
    case.update(groups=np.full((3, 3), -1), limits=np.empty((0, 2), np.float32), samples=np.empty((5, 0), np.float32))
    reading, *_, gains = run(case)
    assert gains.shape == (5, 0)
    np.testing.assert_array_equal(reading, case['observation'])
