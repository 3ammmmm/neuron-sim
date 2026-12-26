"""Compare both execution levels with the independent float32 sample resolver, then a scalar sample walk and exact MSAA record checks."""

import math
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.texture.render_msaa_resolve.reference import render_msaa_resolve
from neuron_sim.render.texture.render_msaa_resolve.reference import render_msaa_resolve as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def scene(shape, layout, seed):
    rng = np.random.default_rng(seed)
    rgb = rng.uniform(-.25, 6, (*shape, 3)).astype(np.float32)
    covered = rng.random(shape) < .6
    depth = rng.integers(1, 10, shape).astype(np.float32)
    geomid = rng.integers(0, 17, shape, dtype=np.int32)
    matid = rng.integers(0, 1000, shape, dtype=np.int64)
    axes = {'global': (), 'camera': shape[1:2], 'view': shape[:2], 'pixel': shape[:-1]}
    sky = rng.random((*axes[layout], 3), dtype=np.float32)
    return rgb, covered, depth, geomid, matid, sky


def compiled(args, tmp_path):
    from nki import _config

    from neuron_sim.render.texture.render_msaa_resolve import kernel
    from neuron_sim.runtime import conv as _conv

    helper = compiled_support.namespace()
    spec, data = kernel.bind(*args)
    program = kernel.build(spec)
    assert program.sbuf_peak <= _conv.CAPACITY
    chunks = []
    for batch, inputs in enumerate(program.batches(data)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = helper['compile_trn2'](program.function, *inputs, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert stats['instructions']['DMA'] <= program.instructions['DMA']
        assert_array_equal(outputs[-1], outputs[-1].astype(bool))
        chunks.append(outputs)
    fields = []
    for name, parts in zip(program.writes, zip(*chunks, strict=True), strict=True):
        host = getattr(data, name)
        physical = np.concatenate(parts)
        assert physical.dtype == (np.float32 if host.dtype == np.float32 else np.int32)
        fields.append(physical.reshape(-1, *host.shape[1:])[:data.nenv].astype(host.dtype))
    return kernel.MsaaResolve(*fields)


def check(actual, expected):
    for name in expected._fields:
        value, target = getattr(actual, name), getattr(expected, name)
        assert value.shape == target.shape and value.dtype == target.dtype
        if name in ('linear_rgb', 'coverage'):
            assert_array_equal(value[~expected.valid], target[~expected.valid])
            if name == 'coverage':
                assert_array_equal(value[target == 1], 1.)
            precise = target.astype(np.float64)
            fraction = np.abs(value - precise) / ((1 + np.abs(precise)) * (16 * np.finfo(np.float32).eps))
            assert fraction.max() <= 1
        else:
            assert_array_equal(value, target, err_msg=name)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('compiled', marks=pytest.mark.compiled)])
def resolve(request, tmp_path):
    from neuron_sim.render.texture.render_msaa_resolve import kernel
    from tests.support import kernel_contract_checks as _testing

    def run(args):
        expected = reference(*args)
        if request.param == 'nki':
            with _testing.simulator_only():
                actual = kernel.render_msaa_resolve(*args)
        else:
            actual = compiled(args, tmp_path)
        check(actual, expected)
        return actual

    return run


@pytest.mark.parametrize('shape,layout', [
    ((1, 1, 4, 0), 'global'), ((1, 2, 1), 'camera'), ((7, 3, 5, 2), 'view'),
    ((7, 2, 3, 5, 3), 'pixel'), ((129, 3, 2, 4, 4), 'camera'), ((129, 2, 7, 8), 'view'),
])
def test_views(resolve, shape, layout):
    resolve(scene(shape, layout, 174 + shape[-1]))


@pytest.mark.parametrize('empty', [False, True])
def test_partial_and_clear(resolve, empty):
    args = scene((1, 1, 4), 'global', 20)
    rgb, covered, depth, geomid, matid, sky = args
    rgb[:] = [[4, 0, 0], [9, 9, 9], [0, 0, 2], [0, 9, 9]]
    sky[:] = [0, 1, .5]
    covered[:] = False if empty else [True, False, True, False]
    depth[:] = [5, 1, 2, 3]
    geomid[:] = [1, 3, 7, 4]
    matid[:] = [6, 2, 9, 1]
    result = resolve(args)
    if empty:
        assert not result.valid.item()
        assert_array_equal(result.linear_rgb[0, 0], sky)
    else:
        assert_array_equal(result.linear_rgb[0, 0], [1, .5, .75])
        assert (result.coverage.item(), result.depth.item(), result.geomid.item(), result.matid.item()) == (.5, 2, 7, 9)


@pytest.mark.parametrize('base', [0, 2**24])
def test_tied_record(resolve, base):
    args = scene((1, 1, 4), 'global', 21)
    _, covered, depth, geomid, matid, _ = args
    covered.fill(True)
    depth[:] = [2, 2, 2, 3]
    geomid[:] = [base + 1, base, base, 0]
    matid[:] = [0, 2147483647, 1, 3]
    assert resolve(args).matid.item() == 2147483647


@pytest.mark.parametrize('last_live', [True, False])
def test_invalid_whole_sample(resolve, last_live):
    args = scene((7, 2, 2, 9), 'pixel', 22)
    rgb, covered, depth, geomid, matid, _ = args
    covered.fill(True)
    depth[:] = [0, -1, np.nan, np.inf, 1, 2, 3, 4, 5]
    geomid[..., 4] = matid[..., 5] = -1
    rgb[..., 6, 1] = -np.inf
    rgb[..., 7, 2] = np.nan
    covered[..., 8] = last_live
    assert_array_equal(resolve(args).valid, last_live)


@pytest.mark.simulator
def test_nki_clear_previous_frame():
    from neuron_sim.render.texture.render_msaa_resolve import kernel
    from tests.support import kernel_contract_checks as _testing

    args = scene((7, 2, 3, 4), 'camera', 24)
    args[1].fill(True)
    spec, data = kernel.bind(*args)
    with _testing.simulator_only():
        program = kernel.build(spec)
        first = program.simulate(data)
        second = program.simulate(first.replace(covered=np.zeros_like(args[1])))
    assert first.valid.all()
    check(second, reference(args[0], np.zeros_like(args[1]), *args[2:]))


@pytest.mark.simulator
def test_nki_reject_split_record(monkeypatch):
    from neuron_sim.render.texture.render_msaa_resolve import kernel
    from tests.support import kernel_contract_checks as _testing

    args = scene((1, 1, 3), 'global', 23)
    args[1].fill(True)
    args[2][:] = [3, 1, 2]
    args[4][:] = [11, 22, 33]
    emit = kernel.emit

    def split(cx, spec):
        emit(cx, spec)
        cx.issue('copy', cx.fields['matid'], cx.fields['sample_matid'].cols(0))

    monkeypatch.setattr(kernel, 'emit', split)
    with _testing.simulator_only():
        actual = kernel.render_msaa_resolve(*args)
    assert actual.depth.item() == 1 and actual.matid.item() == 11
    with pytest.raises(AssertionError, match='matid'):
        check(actual, reference(*args))


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _check(rgb, covered, depth, geomid, matid, background):
    pixels = depth.shape[:-1]
    samples = depth.shape[-1]
    expected = np.empty((*pixels, 3), np.float64)
    coverage = np.zeros(pixels, depth.dtype)
    distance = np.full(pixels, -1, depth.dtype)
    geometry = np.full(pixels, -1, geomid.dtype)
    material = np.full(pixels, -1, matid.dtype)
    for pixel in np.ndindex(pixels):
        address = {1: (), 2: (pixel[1],), 3: pixel[:2]}.get(background.ndim, pixel)
        sky = background[address]
        total = np.zeros(3, np.float64)
        winner = None
        count = 0
        for slot in range(samples):
            index = (*pixel, slot)
            if (not covered[index] or not math.isfinite(depth[index]) or depth[index] <= 0
                    or min(geomid[index], matid[index]) < 0 or not all(map(math.isfinite, rgb[index]))):
                total += sky
                continue
            total += rgb[index]
            count += 1
            key = (depth[index], geomid[index], slot)
            if winner is None or key < winner:
                winner = key
                distance[pixel], geometry[pixel], material[pixel] = depth[index], geomid[index], matid[index]
        expected[pixel] = total / samples if count else sky
        coverage[pixel] = count / samples if samples else 0

    with np.errstate(all='raise'):
        result = render_msaa_resolve(rgb, covered, depth, geomid, matid, background)
    for actual, ref in zip(result[1:], (coverage, distance, geometry, material, coverage > 0), strict=True):
        np.testing.assert_array_equal(actual, ref, strict=True)
    assert result.linear_rgb.shape == expected.shape and result.linear_rgb.dtype == depth.dtype
    np.testing.assert_array_equal(result.linear_rgb[~result.valid], expected[~result.valid])
    error = np.abs(result.linear_rgb - expected) / (1 + np.abs(expected))
    ratio = error.max() / (16 * np.finfo(depth.dtype).eps)
    assert ratio <= 1
    return result, ratio


@pytest.mark.parametrize('shape,layout', [
    ((1, 1, 4, 0), 'global'), ((1, 2, 1), 'camera'), ((7, 3, 5, 2), 'view'),
    ((7, 2, 3, 5, 3), 'pixel'), ((129, 3, 2, 4, 4), 'camera'), ((129, 2, 7, 8), 'view'),
])
def test_camera_layouts(dtype, shape, layout, record_property):
    rng = np.random.default_rng(74)
    rgb = rng.uniform(-0.25, 6, (*shape, 3)).astype(dtype)
    covered = rng.random(shape) < 0.6
    depth = rng.integers(1, 10, shape).astype(dtype)
    geomid = rng.integers(0, 12, shape, dtype=np.int32)
    matid = rng.integers(0, 20, shape, dtype=np.int64)
    axes = {'global': (), 'camera': shape[1:2], 'view': shape[:2], 'pixel': shape[:-1]}
    background = rng.random((*axes[layout], 3)).astype(dtype)
    _, ratio = _check(rgb, covered, depth, geomid, matid, background)
    record_property('max_error_ratio', float(ratio))


def test_partial_background_and_nearest_record(dtype):
    rgb = np.array([[[[4, 0, 0], [9, 9, 9], [0, 0, 2], [0, 9, 9]]]], dtype)
    covered = np.array([[[True, False, True, False]]])
    depth = np.array([[[5, 1, 2, 3]]], dtype)
    geomid = np.array([[[1, 3, 7, 4]]], np.int32)
    matid = np.array([[[6, 2, 9, 1]]], np.int32)
    sky = np.array([0, 1, 0.5], dtype)
    result, _ = _check(rgb, covered, depth, geomid, matid, sky)
    np.testing.assert_array_equal(result.linear_rgb, [[[1, 0.5, 0.75]]])
    assert (result.coverage.item(), result.depth.item(), result.geomid.item(), result.matid.item()) == (0.5, 2, 7, 9)
    covered.fill(False)
    empty, _ = _check(rgb, covered, depth, geomid, matid, sky)
    assert not empty.valid.item() and result.valid.item()


def test_equal_depth_then_geometry_then_slot(dtype):
    depth = np.array([[[2, 2, 2, 3]]], dtype)
    geomid = np.array([[[8, 4, 4, 0]]], np.int32)
    matid = np.array([[[0, 9, 1, 3]]], np.int32)
    rgb = np.arange(12, dtype=dtype).reshape(1, 1, 4, 3)
    result, _ = _check(rgb, np.ones_like(depth, bool), depth, geomid, matid, np.ones(3, dtype))
    assert result.matid.item() == 9 and result.coverage.item() == 1
    np.testing.assert_array_equal(result.linear_rgb, [[[4.5, 5.5, 6.5]]])


def test_invalid_samples_replace_whole_record(dtype):
    depth = np.array([[[0, -1, np.nan, np.inf, 1, 2, 3, 4, 5]]], dtype)
    geomid = np.arange(9, dtype=np.int32).reshape(depth.shape)
    matid = geomid.copy()
    geomid[..., 4] = matid[..., 5] = -1
    rgb = np.full((*depth.shape, 3), 20, dtype)
    rgb[..., 6, 1] = np.inf
    rgb[..., 7, 2] = np.nan
    rgb[..., 8, :] = 0
    covered = np.ones_like(depth, bool)
    sky = np.array([0.5, 1, 2], dtype)
    result, _ = _check(rgb, covered, depth, geomid, matid, sky)
    assert result.valid.item() and result.depth.item() == 5
    covered[..., 8] = False
    empty, _ = _check(rgb, covered, depth, geomid, matid, sky)
    assert not empty.valid.item()


def test_reject_mismatched_buffers(dtype):
    depth = np.ones((1, 2, 3, 4), dtype)
    ids = np.zeros_like(depth, np.int32)
    rgb = np.ones((*depth.shape, 3), dtype)
    covered = np.ones_like(depth, bool)
    sky = np.zeros(3, dtype)
    with pytest.raises(ValueError, match='sample buffers'):
        render_msaa_resolve(rgb, covered, depth, ids[:, :1], ids, sky)
    with pytest.raises(ValueError, match='background'):
        render_msaa_resolve(rgb, covered, depth, ids, ids, np.zeros((3, 3), dtype))
    with pytest.raises(TypeError, match='boolean'):
        render_msaa_resolve(rgb, ids, depth, ids, ids, sky)
    with pytest.raises(TypeError, match='precision'):
        render_msaa_resolve(rgb, covered, depth, ids, ids, sky.astype(np.float16))
