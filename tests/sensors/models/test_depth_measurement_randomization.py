"""Hand-computed depth frames and an independent scalar distance search.

Compare both physical execution paths to the reference, including all reason bits.
"""

from dataclasses import replace
from math import ceil, prod
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sensors.models.depth_measurement_randomization.reference import depth_measurement_randomization
from neuron_sim.sensors.models.depth_measurement_randomization import reference as numpy_ref
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_frame(dtype, distances):
    depth = np.array([distances], dtype=dtype)
    return dict(depth=depth, valid=np.ones(depth.shape, bool), bounds=np.array([[1, 4]], dtype),
                noise_base=np.zeros(1, dtype), noise_slope=np.zeros(1, dtype), drop_probability=np.zeros(1, dtype),
                levels=np.array([7]), noise_sample=np.zeros_like(depth), drop_sample=np.zeros_like(depth))


def scalar(depth, valid, bounds, noise_base, noise_slope, drop_probability, levels, noise_sample, drop_sample):
    expected = np.full(depth.shape, -1., np.float64)
    measured, invalid, dropped, below, above = np.zeros((5, *depth.shape), bool)
    for env, (low, high) in enumerate(bounds.astype(np.float64)):
        table = np.linspace(low, high, levels[env])
        for pixel in np.ndindex(depth.shape[1:]):
            index = (env, *pixel)
            distance = float(depth[index])
            if not valid[index] or not (0 < distance < np.inf):
                invalid[index] = True
                continue
            if drop_sample[index] < drop_probability[env]:
                dropped[index] = True
                continue
            measured[index] = True
            sigma = float(noise_base[env]) + distance * float(noise_slope[env])
            value = distance + float(noise_sample[index]) * sigma
            if value < low:
                below[index] = True
                expected[index] = low
            elif value > high:
                above[index] = True
                expected[index] = high
            else:
                expected[index] = min(reversed(table), key=lambda entry: abs(entry - value))
    return expected, measured, valid, invalid, dropped, below, above


def reference_check(inputs):
    for field in inputs.values():
        field.flags.writeable = False
    expected, *flags = scalar(**inputs)
    result = depth_measurement_randomization(**inputs)
    assert result.depth.dtype == inputs['depth'].dtype
    assert result.depth.shape == expected.shape
    for actual, reference in zip(result[1:], flags, strict=True):
        assert_array_equal(actual, reference, strict=True)
    assert not np.shares_memory(result.input_valid, inputs['valid'])
    if result.depth.dtype == np.float32:
        near, far = inputs['bounds'].T.reshape(2, len(inputs['bounds']), *([1] * (expected.ndim - 1)))
        exact = ~result.valid | (expected == near) | (expected == far)
        assert_array_equal(result.depth[exact], expected[exact])
        ratio = abs(result.depth - expected) / (16 * np.finfo(np.float32).eps * (abs(expected) + 1))
        assert ratio.max() <= 1
    else:
        assert_array_equal(result.depth, expected)
    return result


def test_zero_noise_and_endpoints(dtype):
    inputs = reference_frame(dtype, [0.25, 1, 1.5, 3, 4, 8])
    inputs['noise_sample'][:] = [-10, 1, 5, -4, 3, 2]
    result = reference_check(inputs)
    assert_array_equal(result.depth, [[1, 1, 1.5, 3, 4, 4]])
    assert_array_equal(result.clipped_near, [[True, False, False, False, False, False]])
    assert_array_equal(result.clipped_far, [[False, False, False, False, False, True]])


def test_noise_before_clip_and_quantization(dtype):
    inputs = reference_frame(dtype, [0.5, 5, 1.125, 2, 3, 1, 4])
    inputs['noise_base'][:] = 0.125
    inputs['noise_slope'][:] = 0.25
    inputs['noise_sample'][:] = [4, -1, 0.5, 1, 1, -1, 1]
    result = reference_check(inputs)
    assert_array_equal(result.depth, [[1.5, 3.5, 1.5, 2.5, 4, 1, 4]])
    assert_array_equal(result.clipped_near, [[False] * 5 + [True, False]])
    assert_array_equal(result.clipped_far, [[False] * 6 + [True]])


def test_midpoints_round_up(dtype):
    inputs = reference_frame(dtype, [1.25, 1.75, 2.25, 2.75, 3.25, 3.75, np.nextafter(dtype(1.25), dtype(1))])
    assert_array_equal(reference_check(inputs).depth, [[1.5, 2, 2.5, 3, 3.5, 4, 1]])


def test_clipping_flags_before_rounding(dtype):
    inputs = reference_frame(dtype, [1, 1, 4, 4])
    inputs['noise_base'][:] = 0.125
    inputs['noise_sample'][:] = [-1, 1, -1, 1]
    result = reference_check(inputs)
    assert_array_equal(result.depth, [[1, 1, 4, 4]])
    assert_array_equal(result.clipped_near, [[True, False, False, False]])
    assert_array_equal(result.clipped_far, [[False, False, False, True]])


def test_drop_strict_threshold(dtype):
    inputs = reference_frame(dtype, [0.5, 2, 5, 3])
    inputs['drop_probability'][:] = 0.5
    inputs['drop_sample'][:] = [0, 0.5, 0.25, 0.75]
    result = reference_check(inputs)
    assert_array_equal(result.dropped, [[True, False, True, False]])
    assert_array_equal(result.depth, [[-1, 2, -1, 3]])


@pytest.mark.parametrize('probability', [0, 1])
def test_reference_invalid_precedes_dropout(dtype, probability):
    inputs = reference_frame(dtype, [np.nan, np.inf, -np.inf, -1, 0, 2, 3])
    inputs['valid'][0, 5] = False
    inputs['drop_probability'][:] = probability
    inputs['drop_sample'][:] = np.nextafter(dtype(1), dtype(0))
    with np.errstate(all='raise'):
        result = reference_check(inputs)
    assert_array_equal(result.invalid, [[True] * 6 + [False]])
    assert_array_equal(result.dropped, [[False] * 6 + [bool(probability)]])
    assert_array_equal(result.depth, [[-1] * 6 + [-1 if probability else 3]])


def test_tail_permutation_and_sample_isolation(dtype):
    rng = np.random.default_rng(810)
    shape = (129, 2, 3, 4)
    rows = np.arange(shape[0])
    inputs = dict(depth=rng.uniform(0.1, 9, shape).astype(dtype), valid=rng.random(shape) > 0.1,
                  bounds=np.column_stack((0.25 + rows / 256, 5 + rows / 64)).astype(dtype),
                  noise_base=(rows / 512).astype(dtype), noise_slope=((rows % 7) / 32).astype(dtype),
                  drop_probability=((rows % 5) / 8).astype(dtype), levels=3 + rows % 21,
                  noise_sample=rng.normal(size=shape).astype(dtype), drop_sample=rng.random(shape, dtype=dtype))
    original = reference_check(inputs)
    order = rng.permutation(rows)
    shuffled = reference_check({name: field[order] for name, field in inputs.items()})
    for actual, reference in zip(shuffled, original, strict=True):
        assert_array_equal(actual, reference[order], strict=True)
    for name, value in [('noise_sample', 10), ('drop_sample', 0)]:
        samples = inputs[name].copy()
        samples[-1] = value
        changed = reference_check({**inputs, name: samples})
        assert np.any(changed.depth[-1] != original.depth[-1])
        for actual, reference in zip(changed, original, strict=True):
            assert_array_equal(actual[:-1], reference[:-1], strict=True)


@pytest.mark.parametrize(('field', 'value'), [
    ('valid', [[1, 1]]), ('noise_sample', [[0.]]), ('drop_sample', [[0., 1.]]),
    ('bounds', [[2., 2.]]), ('bounds', [[0., np.inf]]), ('levels', [1]), ('levels', [2.5]),
    ('noise_slope', [-1.]), ('noise_base', [np.nan]), ('drop_probability', [1.1]), ('drop_probability', [[0.]]),
])
def test_bad_inputs(field, value):
    inputs = reference_frame(np.float64, [1, 2])
    inputs[field] = np.asarray(value)
    with pytest.raises(ValueError):
        depth_measurement_randomization(**inputs)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def runner(request):
    if request.param == 'nki':
        return None
    compiler = compiled_support.fresh()
    compile_neff = compiler._compile_bir_to_neff

    def observe(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        compiled = compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)
        assert compiled.target == 'trn2'
        return compiled

    def execute(leaf, *args):
        with TemporaryDirectory() as folder, patch.object(compiler, '_compile_bir_to_neff', observe):
            path, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=folder, simulate_compiled=True)
            assert Path(path).stat().st_size > 0
            counts = compiler.instruction_counts(folder)
            assert counts['TENSOR_TENSOR'] and counts['RECIPROCAL'] and counts['CAST']
            stats = resources(Path(folder))
            assert 0 < stats['sbuf_bytes_per_partition'] <= leaf.sbuf_peak
            assert stats['instructions']['DMA'] == leaf.instructions['DMA']
            return outputs

    return execute


def kernel_check(runner, inputs, group=1):
    import nki

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.models.depth_measurement_randomization import kernel as device

    saved = {name: value.copy() for name, value in inputs.items()}
    expected = numpy_ref.depth_measurement_randomization(**inputs)
    calls = []

    def launch(leaf, *args):
        assert isinstance(leaf, _conv.Kernel) and 0 < leaf.sbuf_peak <= _conv.CAPACITY
        assert leaf.reads == tuple(inputs) and leaf.writes == expected._fields
        assert leaf.G == group
        assert leaf.instructions['DMA'] == 16 and leaf.instructions['Vector'] > 0
        calls.append(leaf.function)
        outputs = leaf.simulate_batch(*args) if runner is None else runner(leaf, *args)
        assert outputs[0].dtype == np.float32
        for mask in outputs[1:]:
            assert mask.dtype == np.int32 and np.isin(mask, [0, 1]).all()
        return outputs

    with patch.object(numpy_ref, 'depth_measurement_randomization', side_effect=AssertionError('fallback')), \
            patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
        actual = device.depth_measurement_randomization(**inputs, G=group, launch=launch)
        assert simulate.call_count == (len(calls) if runner is None else 0)
        if runner is None:
            assert all(call.args[0] is fn for call, fn in zip(simulate.call_args_list, calls, strict=True))
    shape = inputs['depth'].shape
    assert len(calls) == ceil(shape[0] / (128 * group)) * ceil(prod(shape[1:]) / (512 // group))
    for name, original in saved.items():
        np.testing.assert_array_equal(inputs[name], original, strict=True)
    assert actual._fields == expected._fields
    for value, target in zip(actual[1:], expected[1:], strict=True):
        np.testing.assert_array_equal(value, target, strict=True)
    assert actual.depth.dtype == np.float32 and actual.depth.shape == shape
    near, far = inputs['bounds'].T.reshape(2, shape[0], *([1] * (len(shape) - 1)))
    fixed = ~expected.valid | (expected.depth == near) | (expected.depth == far)
    np.testing.assert_array_equal(actual.depth[fixed].view(np.uint32), expected.depth[fixed].view(np.uint32))
    reference = expected.depth.astype(np.float64)
    error = np.abs(actual.depth - reference)
    ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(reference)))
    assert ratio.max() <= 1
    return actual


def kernel_frame(values):
    depth = np.array(values, np.float32)
    nenv = len(depth)
    return dict(depth=depth, valid=np.ones(depth.shape, bool), bounds=np.tile(np.array([1, 4], np.float32), (nenv, 1)),
                noise_base=np.zeros(nenv, np.float32), noise_slope=np.zeros(nenv, np.float32),
                drop_probability=np.zeros(nenv, np.float32), levels=np.full(nenv, 7),
                noise_sample=np.zeros_like(depth), drop_sample=np.full_like(depth, .5))


def test_midpoint(runner):
    inputs = kernel_frame([[1.25, 1.75, 2.25, 2.75, 3.25, 3.75, np.nextafter(np.float32(1.25), np.float32(1))]])
    np.testing.assert_array_equal(kernel_check(runner, inputs).depth, [[1.5, 2, 2.5, 3, 3.5, 4, 1]])


def test_zero_noise_bounds(runner):
    inputs = kernel_frame([[.25, 1, 1.125, 3.875, 4, 5]])
    inputs['noise_sample'][:] = [-10, 11, 9, 7, 3, -2]
    actual = kernel_check(runner, inputs)
    np.testing.assert_array_equal(actual.clipped_near, [[True, False, False, False, False, False]])
    np.testing.assert_array_equal(actual.clipped_far, [[False, False, False, False, False, True]])


def test_noise_before_clip(runner):
    inputs = kernel_frame([[.5, 5, 1.125, 2, 3, 1, 4]])
    inputs['noise_base'][:] = .125
    inputs['noise_slope'][:] = .25
    inputs['noise_sample'][:] = [4, -1, .5, 1, 1, -1, 1]
    np.testing.assert_array_equal(kernel_check(runner, inputs).depth, [[1.5, 3.5, 1.5, 2.5, 4, 1, 4]])


@pytest.mark.parametrize('probability', [0, 1])
def test_kernel_invalid_precedes_dropout(runner, probability):
    inputs = kernel_frame([[np.nan, np.inf, -np.inf, 0, -1, 2, 3], [2] * 7])
    inputs['valid'][0, 5] = False
    inputs['drop_probability'][0] = probability
    inputs['drop_sample'][:] = np.nextafter(np.float32(1), np.float32(0))
    inputs['noise_slope'][:] = .5
    inputs['noise_sample'][:] = 1
    actual = kernel_check(runner, inputs)
    np.testing.assert_array_equal(actual.depth[1], 3)
    assert actual.invalid.sum() == 6 and actual.dropped.sum() == probability


def test_strict_dropout(runner):
    inputs = kernel_frame([[.5, 1.5, 5, 2]])
    inputs['drop_probability'][:] = .5
    inputs['drop_sample'][:] = [0, .5, .25, .75]
    np.testing.assert_array_equal(kernel_check(runner, inputs).depth, [[-1, 1.5, -1, 2]])


def test_one_pixel_per_environment(runner):
    inputs = kernel_frame([.1, 2.5, 2.25, 3.9, 4, 5, 2.625])
    inputs['levels'][:] = [2, 2, 4, 7, 10, 255, 2**23]
    kernel_check(runner, inputs)


@pytest.mark.parametrize(('nenv', 'group'), [(7, 1), (129, 1), (129, 2)])
def test_dynamic_calibration(runner, nenv, group):
    rng = np.random.default_rng(810)
    shape = (nenv, 2, 3, 4)
    inputs = kernel_frame(rng.uniform(.1, 9, shape))
    rows = np.arange(nenv)
    inputs['bounds'][:] = np.column_stack((.25 + rows / 256, 5 + rows / 64))
    inputs['levels'][:] = 3 + rows % 21
    inputs['noise_base'][:] = rows / 512
    inputs['noise_slope'][:] = (rows % 7) / 32
    inputs['drop_probability'][:] = (rows % 5) / 8
    inputs['valid'][:] = rng.random(shape) > .1
    inputs['noise_sample'][:] = rng.normal(size=shape)
    inputs['drop_sample'][:] = rng.random(shape, dtype=np.float32)
    kernel_check(runner, inputs, group)


def test_tail_samples(runner):
    inputs = kernel_frame(np.full((129, 3), 2))
    inputs['noise_base'][:] = .5
    inputs['drop_probability'][:] = .5
    inputs['noise_sample'][-1] = [-1, 1, 3]
    inputs['drop_sample'][-1, 1] = 0
    actual = kernel_check(runner, inputs)
    np.testing.assert_array_equal(actual.depth[:-1], 2)
    np.testing.assert_array_equal(actual.depth[-1], [1.5, -1, 3.5])


def test_pixel_tiles(runner):
    inputs = kernel_frame(np.linspace(.125, 6, 513)[None, :])
    inputs['valid'][0, 511] = False
    actual = kernel_check(runner, inputs)
    np.testing.assert_array_equal(actual.depth[0, -2:], [-1, 4])
