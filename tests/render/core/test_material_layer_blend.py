"""Scalar material reductions and hand-filtered texture samples.

Then physical NKI and scheduled trn2 batches compared to the float32 material reference.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.core.material_layer_blend.reference import run
from neuron_sim.render.core.material_layer_blend.reference import run as kernel_reference
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def scene(dtype, shape=(1,)):
    def field(value):
        return np.broadcast_to(np.asarray(value, dtype), (*shape, *np.shape(value))).copy()

    return dict(rgb=field([[2, 0, 0], [0, 1, 0], [0, 0, 0.5]]), roughness=field([0, 0.25, 1]),
                local_normal=field([[7, 0, 0], [0, 2, 0], [0, 0, 0.5]]), weight_texture=field([2, 3, 5]),
                layer_valid=np.ones((*shape, 3), bool), tangent=field([0, 4, 0]), bitangent=field([0, 0, -2]),
                normal=field([3, 0, 0]), valid=np.ones(shape, bool))


def unit(vector):
    return np.asarray(vector, np.float64) / math.hypot(*vector)


def reference(data, samples):
    shape = data['valid'].shape
    weights = np.zeros(samples.shape)
    rgb = np.zeros((*shape, 3))
    roughness = np.zeros(shape)
    world = np.zeros_like(rgb)
    valid = np.zeros(shape, bool)
    for pixel in np.ndindex(shape):
        normal = data['normal'][pixel]
        if not data['valid'][pixel] or not np.isfinite(normal).all() or not normal.any():
            continue
        indices = [index for index in np.flatnonzero(data['layer_valid'][pixel])
                   if all(np.isfinite(data[key][pixel][index]).all() for key in ('rgb', 'roughness', 'local_normal'))]
        if not indices:
            continue
        valid[pixel] = True
        amounts = {index: float(samples[pixel][index]) for index in indices
                   if math.isfinite(samples[pixel][index]) and samples[pixel][index] > 0} or {indices[0]: 1.0}
        total = math.fsum(amounts.values())
        local = np.zeros(3)
        for index, amount in amounts.items():
            slot = (*pixel, index)
            fraction = amount / total
            weights[slot] = fraction
            rgb[pixel] += fraction * data['rgb'][slot].astype(float)
            roughness[pixel] += fraction * float(data['roughness'][slot])
            direction = data['local_normal'][slot]
            local += fraction * (unit(direction) if direction.any() else np.array([0., 0., 1.]))
        axes = [data[key][pixel] for key in ('tangent', 'bitangent', 'normal')]
        if math.hypot(*local) <= np.finfo(normal.dtype).eps or not all(
                axis.any() and np.isfinite(axis).all() for axis in axes):
            world[pixel] = unit(normal)
        else:
            world[pixel] = unit(np.column_stack(list(map(unit, axes))) @ local)
    return weights, rgb, roughness, world, valid


def compare(actual, expected):
    ratio = np.abs(actual.astype(float) - expected) / (1 + np.abs(expected))
    assert np.all(ratio <= 16 * np.finfo(actual.dtype).eps), ratio.max()


def check(data, samples=None):
    expected = reference(data, data['weight_texture'] if samples is None else samples)
    before = {key: value.copy() for key, value in data.items()}
    with np.errstate(all='raise'):
        result = run(**data)
    for key, value in before.items():
        np.testing.assert_array_equal(data[key], value, strict=True)
    np.testing.assert_array_equal(result.valid, expected[-1], strict=True)
    for actual, target in zip(result[:-1], expected[:-1], strict=True):
        assert actual.shape == target.shape and actual.dtype == data['rgb'].dtype
        np.testing.assert_array_equal(actual[~result.valid], 0)
        compare(actual, target)
    np.testing.assert_array_equal(result.weights[expected[0] == 0], 0)
    compare(result.weights.sum(-1), result.valid.astype(float))
    return result


def test_three_way(dtype):
    result = check(scene(dtype))
    compare(result.weights, np.array([[0.2, 0.3, 0.5]]))
    compare(result.rgb, np.array([[0.4, 0.3, 0.25]]))
    compare(result.roughness, np.array([0.575]))
    compare(result.world_normal, unit([5, 2, -3])[None])


@pytest.mark.parametrize('count', [0, 1, 2])
def test_layer_count(dtype, count):
    data = scene(dtype)
    for key in ('rgb', 'roughness', 'local_normal', 'weight_texture', 'layer_valid'):
        data[key] = data[key][:, :count]
    result = check(data)
    if count == 1:
        np.testing.assert_array_equal(result.weights, 1)
        np.testing.assert_array_equal(result.rgb, data['rgb'][:, 0])
        np.testing.assert_array_equal(result.world_normal, [[0, 1, 0]])


def test_masks_and_fallback(dtype):
    data = scene(dtype, (7,))
    data['weight_texture'][:2] = [[0, 0, 0], [-1, np.nan, np.inf]]
    data['layer_valid'][:2, 0] = False
    data['layer_valid'][2] = False
    data['valid'][3] = False
    data['normal'][4] = 0
    data['layer_valid'][5, 1] = False
    data['rgb'][5, 1] = np.nan
    data['roughness'][5, 1] = np.inf
    data['local_normal'][5, 1] = np.nan
    data['rgb'][6, 0] = np.inf
    data['weight_texture'][6, 1] = -2
    result = check(data)
    np.testing.assert_array_equal(result.valid, [True, True, False, False, False, True, True])
    np.testing.assert_array_equal(result.weights[:2], [[0, 1, 0], [0, 1, 0]])


def test_normal_fallback(dtype):
    data = scene(dtype, (4,))
    data['weight_texture'][0] = [4, 4, 0]
    data['local_normal'][0, 1] = [-13, 0, 0]
    data['local_normal'][1] = 0
    data['tangent'][2] = 0
    data['bitangent'][3] = np.nan
    result = check(data)
    np.testing.assert_array_equal(result.valid, True)
    np.testing.assert_array_equal(result.world_normal, np.tile([1, 0, 0], (4, 1)))


def test_texture_edges(dtype):
    data = scene(dtype, (1, 7))
    data['weight_texture'] = np.array([[[8, 0, 0], [0, 4, 0]], [[0, 0, 2], [2, 2, 2]]], np.uint8)
    data['uv'] = np.array([[[-1, 0], [1, 0], [0, 2], [1, 1], [0.5, 0.5], [0.5, 0], [0.25, 0.75]]], dtype)
    samples = np.array([[[8, 0, 0], [0, 4, 0], [0, 0, 2], [2, 2, 2], [2.5, 1.5, 1], [4, 2, 0], [0, 0, 2]]])
    check(data, samples / 255)


def test_missing_sample_and_black_surface(dtype):
    data = scene(dtype, (3,))
    data['weight_texture'] = np.zeros((1, 1, 3), dtype)
    data['uv'] = np.array([[0, 0], [np.nan, 0], [0, np.inf]], dtype)
    data['rgb'][:] = 0
    result = run(**data)
    np.testing.assert_array_equal(result.valid, [True, False, False])
    np.testing.assert_array_equal(result.weights, [[1, 0, 0], [0, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(result.rgb, 0)
    np.testing.assert_array_equal(result.roughness, 0)
    np.testing.assert_array_equal(result.world_normal, [[0, 1, 0], [0, 0, 0], [0, 0, 0]])


def test_weight_scale(dtype):
    data = scene(dtype, (2,))
    data['weight_texture'][:] = np.array([np.finfo(dtype).max, np.finfo(dtype).tiny], dtype)[:, None]
    check(data, np.ones((2, 3)))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_cameras_and_next_frame(dtype, nenv):
    shape = (nenv, 2, 2, 3)
    data = scene(dtype, shape)
    rng = np.random.default_rng(59)
    frames, _ = np.linalg.qr(rng.normal(size=(*shape, 3, 3)))
    for index, key in enumerate(('tangent', 'bitangent', 'normal')):
        data[key][:] = frames[..., index]
    data['bitangent'][:, 1] *= -1
    for _ in range(2):
        for key in ('weight_texture', 'rgb', 'roughness', 'local_normal'):
            data[key][:] = rng.random(data[key].shape)
        data['local_normal'][..., :2] -= 0.5
        data['weight_texture'] *= 8
        data['valid'][:] = rng.random(shape) > 0.15
        data['layer_valid'][:] = rng.random((*shape, 3)) > 0.25
        check(data)


def compile_batch(kernel, inputs, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compile_trn2 = compiled.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, outputs = compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(outputs))]

    def replay(batch):
        for name, value in zip(kernel.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return outputs, replay


def kernel_compare(outputs, expected, start):
    indices = np.arange(start, start + 128)
    indices[indices >= expected.valid.shape[0]] = 0
    valid = expected.valid[indices]
    np.testing.assert_array_equal(outputs[-1].reshape(valid.shape), valid.astype(np.int32), strict=True)
    for name, tile, field in zip(expected._fields[:-1], outputs[:-1], expected[:-1], strict=True):
        target = field[indices]
        actual = tile.reshape(target.shape)
        assert actual.dtype == target.dtype == np.float32
        np.testing.assert_array_equal(actual[~valid], 0.)
        if name == 'weights':
            endpoints = (target == 0) | (target == 1)
            np.testing.assert_array_equal(actual[endpoints], target[endpoints])
        error = np.abs(actual.astype(float) - target)
        ratio = error / ((np.abs(target.astype(float)) + 1) * (16 * np.finfo(np.float32).eps))
        assert np.all(ratio <= 1), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def kernel_check(request, tmp_path_factory):
    from neuron_sim.render.core.material_layer_blend import kernel as blend
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    kernels, programs = {}, {}

    def run(args):
        expected = kernel_reference(**args)
        spec, data = blend.bind(**args)
        if spec not in kernels:
            kernels[spec] = blend.build(spec)
        kernel = kernels[spec]
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        for index, batch in enumerate(kernel.batches(data)):
            if request.param == 'nki':
                with _testing.simulator_only():
                    outputs = kernel.simulate_batch(*batch)
            elif spec not in programs:
                outputs, programs[spec] = compile_batch(kernel, batch, tmp_path_factory.mktemp('material'))
            else:
                outputs = programs[spec](batch)
            kernel_compare(outputs, expected, index * 128)
        return expected

    return run


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_cameras_and_rebind(kernel_check, nenv):
    shape = (nenv, 2, 3)
    data = scene(np.float32, shape)
    rng = np.random.default_rng(159 + nenv)
    for _ in range(2):
        frame, _ = np.linalg.qr(rng.normal(size=(*shape, 3, 3)))
        for index, name in enumerate(('tangent', 'bitangent', 'normal')):
            data[name][:] = frame[..., index] * (index + 2)
        data['bitangent'][:, 1] *= -1
        for name in ('rgb', 'roughness', 'weight_texture'):
            data[name][:] = rng.random(data[name].shape)
        data['local_normal'][:] = rng.normal(size=data['local_normal'].shape)
        data['layer_valid'][:] = rng.random(data['layer_valid'].shape) > .25
        data['valid'][:] = rng.random(shape) > .1
        kernel_check(data)


def test_background(kernel_check):
    data = scene(np.float32, (7, 2, 3))
    data['valid'][:, 0] = False
    data['rgb'][:, 0] = 1000
    data['layer_valid'][:, 1, 0] = False
    data['normal'][:, 1, 1] = 0
    result = kernel_check(data)
    assert result.valid.sum() == 7


def test_missing_layer(kernel_check):
    data = scene(np.float32, (1, 2, 3))
    data['layer_valid'][..., 1] = False
    data['weight_texture'][..., 1] = 1e20
    data['rgb'][..., 1, :] = -999
    data['local_normal'][..., 1, :] = [0, 0, -1]
    kernel_check(data)


def test_zero_weights(kernel_check):
    data = scene(np.float32, (7, 2, 3))
    data['weight_texture'][:] = 0
    data['weight_texture'][:, 1] = [-1, np.inf, np.nan]
    data['layer_valid'][:] = np.triu(np.ones((3, 3), bool))
    np.testing.assert_array_equal(kernel_check(data).weights[0, 0], np.eye(3))


@pytest.mark.parametrize('field', ['rgb', 'roughness', 'local_normal', 'weight_texture'])
def test_nonfinite_layer(kernel_check, field):
    data = scene(np.float32, (7, 2, 3))
    data[field][:, 0, 0, 0] = np.nan
    data[field][:, 0, 1, 1] = np.inf
    data[field][:, 0, 2, 2] = -np.inf
    data[field][:, 1] = np.nan
    kernel_check(data)


def test_cancellation(kernel_check):
    data = scene(np.float32, (1, 2, 3))
    data['weight_texture'][:] = [4, 4, 0]
    data['local_normal'][..., 1, :] = [-13, 0, 0]
    data['local_normal'][:, 1] = 0
    np.testing.assert_array_equal(kernel_check(data).world_normal[..., 0], 1)


def test_bad_frame(kernel_check):
    data = scene(np.float32, (7, 2, 3))
    for index, name in enumerate(('tangent', 'bitangent', 'normal')):
        data[name][:, 0, index] = 0
        data[name][:, 1, index, 1] = np.nan
    kernel_check(data)


def test_kernel_weight_scale(kernel_check):
    data = scene(np.float32, (1, 2, 3))
    data['weight_texture'][:, 0] = np.finfo(np.float32).max
    data['weight_texture'][:, 1] = np.finfo(np.float32).tiny
    data['weight_texture'][:, 1, 1] = np.finfo(np.float32).smallest_subnormal
    data['normal'][:, 1, 2] = [0, 0, np.finfo(np.float32).smallest_subnormal]
    data['bitangent'][:, 1, 2] = [1, 0, 0]
    kernel_check(data)


@pytest.mark.parametrize('count', [1, 2])
def test_kernel_layer_count(kernel_check, count):
    data = scene(np.float32, (1, 2, 3))
    for name in ('rgb', 'local_normal', 'roughness', 'weight_texture', 'layer_valid'):
        data[name] = data[name][..., :count, :] if data[name].ndim == 5 else data[name][..., :count]
    kernel_check(data)


@pytest.mark.parametrize('dtype', [np.uint8, np.float32])
def test_texture(kernel_check, dtype):
    data = scene(np.float32, (7, 2, 3))
    data['uv'] = np.broadcast_to([[[-1, 0], [1, 0], [1, 2]], [[.5, .5], [.25, .75], [np.nan, 0]]],
                                 (7, 2, 3, 2)).astype(np.float32)
    data['weight_texture'] = np.array([[[8, 0, 0], [0, 4, 0]], [[0, 0, 0], [2, 2, 2]]], dtype)
    before = kernel_check(data)
    data['weight_texture'][0, 0] = [0, 0, 7]
    after = kernel_check(data)
    assert np.any(before.weights != after.weights)
