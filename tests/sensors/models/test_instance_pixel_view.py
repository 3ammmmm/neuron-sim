"""Compare physical NKI launches and simulated trn2 binaries with the reference."""

import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sensors.models.instance_pixel_view.reference import run
from neuron_sim.sensors.models.instance_pixel_view.reference import run as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference(labels, depth, owners, queries):
    shape = (*labels.shape[:2], len(queries))
    expected = {
        'pixel_count': np.zeros(shape, np.int32),
        'bbox': np.zeros((*shape, 4), np.int32),
        'centroid': np.zeros((*shape, 2)),
        'depth_count': np.zeros(shape, np.int32),
        'depth_min': np.full(shape, -1.),
        'depth_max': np.full(shape, -1.),
        'depth_mean': np.full(shape, -1.),
    }
    mapping = dict(enumerate(owners.tolist()))
    for env, cam in np.ndindex(labels.shape[:2]):
        pixels = {}
        for row, col in np.ndindex(labels.shape[2:]):
            key = env, cam, row, col
            owner = mapping.get(int(labels[key]), -1)
            if owner >= 0:
                pixels.setdefault(owner, []).append((col, row, float(depth[key])))
        for slot, query in enumerate(queries):
            points = pixels.get(query, [])
            if not points:
                continue
            key = env, cam, slot
            cols, rows, values = zip(*points, strict=True)
            expected['pixel_count'][key] = len(points)
            expected['bbox'][key] = min(cols), min(rows), max(cols) + 1, max(rows) + 1
            expected['centroid'][key] = [sum(pos + 0.5 for pos in coords) / len(points) for coords in (cols, rows)]
            samples = [value for value in values if math.isfinite(value) and value > 0]
            if samples:
                expected['depth_count'][key] = len(samples)
                expected['depth_min'][key] = min(samples)
                expected['depth_max'][key] = max(samples)
                expected['depth_mean'][key] = math.fsum(samples) / len(samples)
    return expected


def _check(labels, depth, owners, queries):
    owners = np.asarray(owners, np.int64)
    queries = np.asarray(queries, np.int64)
    expected = _reference(labels, depth, owners, queries)
    for array in (labels, depth, owners, queries):
        array.setflags(write=False)
    result = run(labels, depth, owners, queries)
    for name, target in expected.items():
        actual = getattr(result, name)
        assert actual.shape == target.shape
        assert actual.dtype == (depth.dtype if target.dtype.kind == 'f' else np.int32)
        if depth.dtype == np.float32 and name in ('centroid', 'depth_mean'):
            error = np.abs(actual.astype(np.float64) - target) / (np.abs(target) + 1)
            ratio = error.max(initial=0) / (16 * np.finfo(np.float32).eps)
            assert ratio <= 1
            fixed = expected['depth_count'] == 0 if name == 'depth_mean' else expected['pixel_count'] == 0
            np.testing.assert_array_equal(actual[fixed], target[fixed])
        else:
            np.testing.assert_array_equal(actual, target)
    return result


def test_single_pixel_at_bottom_right(dtype):
    labels = np.full((1, 1, 3, 5), -1, np.int32)
    labels[0, 0, 2, 4] = 0
    result = _check(labels, np.full(labels.shape, 3, dtype), [0], [0])
    np.testing.assert_array_equal(result.bbox[0, 0, 0], [4, 2, 5, 3])
    np.testing.assert_array_equal(result.centroid[0, 0, 0], [4.5, 2.5])


def test_split_union_and_repeated_queries(dtype):
    labels = np.array([[[[0, 1, 1, 2, 2], [0, 1, 1, 1, -1], [3, 1, 1, 1, 2]]]], np.int32)
    depth = np.arange(1, 16, dtype=dtype).reshape(labels.shape)
    result = _check(labels, depth, [42, 9, 42, -1], [9, 42, 17, 42])
    np.testing.assert_array_equal(result.pixel_count[0, 0], [8, 5, 0, 5])
    result.bbox[0, 0, 1] = 0
    np.testing.assert_array_equal(result.bbox[0, 0, 3], [0, 0, 5, 3])


def test_missing_depth_does_not_hide_pixels(dtype):
    labels = np.array([[[[1, 1, 1, 1], [0, 0, 0, 0]]]], np.int32)
    depth = np.array([[[[np.nan, np.inf, -1, -np.inf], [2, 0, 5, np.nan]]]], dtype)
    result = _check(labels, depth, [8, 0], [0, 8])
    np.testing.assert_array_equal(result.pixel_count[0, 0], [4, 4])
    np.testing.assert_array_equal(result.depth_count[0, 0], [0, 2])
    np.testing.assert_array_equal(result.depth_mean[0, 0], [-1, 3.5])


@pytest.mark.parametrize('owners', [[], [7, -1, 0]])
def test_background_and_unknown_labels(dtype, owners):
    labels = np.array([[[[-1, -1, -1]], [[-2, 99, 1]]]], np.int32)
    _check(labels, np.ones(labels.shape, dtype), owners, [0, 7])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reference_multicamera(dtype, nenv):
    rng = np.random.default_rng(80 + nenv)
    labels = rng.integers(-1, 8, size=(nenv, 3, 7, 11), dtype=np.int32)
    depth = rng.integers(1, 4096, size=labels.shape).astype(dtype) / 128
    depth[rng.random(labels.shape) < 0.2] = np.nan
    _check(labels[::-1], depth[::-1], [4, 0, -1, 4, 5, 0, 2**35], [5, 4, 2**35, 0, 4, 12])


def test_empty_queries_and_no_cameras(dtype):
    for shape, queries in [((7, 2, 3, 4), []), ((1, 0, 0, 0), [3])]:
        _check(np.zeros(shape, np.int32), np.ones(shape, dtype), [3], queries)


def test_invalid_inputs():
    labels = np.zeros((1, 1, 2, 3), np.int32)
    depth = np.ones(labels.shape, np.float32)
    ids = np.array([2])
    with pytest.raises(ValueError, match='images'):
        run(labels, depth[..., 0], ids, ids)
    with pytest.raises(TypeError, match='depth'):
        run(labels, labels, ids, ids)
    with pytest.raises(TypeError, match='integer'):
        run(depth, depth, ids, ids)
    with pytest.raises(ValueError, match='vectors'):
        run(labels, depth, ids[:, None], ids)
    with pytest.raises(ValueError, match='nonnegative'):
        run(labels, depth, ids, -ids)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, tmp_path):
    import nki
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.models.instance_pixel_view import kernel

    leaves = {}
    launches = 0

    def launch(leaf, args):
        nonlocal launches
        launches += 1
        if request.param == 'nki':
            with patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
                outputs = leaf.simulate_batch(*args)
                simulate.assert_called_once_with(leaf.function)
            return outputs
        folder = tmp_path / str(launches)
        folder.mkdir()
        compile_trn2 = compiled_support.namespace()['compile_trn2']
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert 0 < report['instructions']['DMA'] <= leaf.instructions['DMA']
        assert report['instructions']['Vector'] > 0
        assert report['instructions']['Scalar'] > 0
        graph, = (folder / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        function, = json.loads(graph.read_text())['functions']
        reductions = {ins['op'] for block in function['blocks'] for ins in block['instructions']
                      if ins['opcode'] == 'TensorReduce' and ins['engine'] == 'DVE'}
        assert {'add', 'min', 'max'} <= reductions
        return outputs

    def compare(labels, depth, owners, queries):
        args = labels, depth, np.asarray(owners, np.int64), np.asarray(queries, np.int64)
        spec, data = kernel.bind(*args)
        if spec not in leaves:
            leaves[spec] = kernel.build(spec)
        leaf = leaves[spec]
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        batches = [launch(leaf, inputs) for inputs in leaf.batches(data)]
        assert len(batches) == (data.nenv + 127) // 128
        expected = reference(*args)
        actual = []
        for name, parts in zip(leaf.writes, zip(*batches, strict=True), strict=True):
            goal = getattr(expected, name)
            value = np.concatenate(parts)[:data.nenv].reshape(getattr(data, name).shape)
            assert value.dtype == goal.dtype and value.shape == goal.shape
            actual.append(value)
            if name not in ('centroid', 'depth_mean'):
                assert_array_equal(value, goal, err_msg=name)
                continue
            target = goal.astype(np.float64)
            ratio = abs(value - target) / ((abs(target) + 1) * 16 * np.finfo(np.float32).eps)
            assert ratio.max() <= 1
            empty = expected.pixel_count == 0 if name == 'centroid' else expected.depth_count == 0
            assert_array_equal(value[empty].view(np.uint32), goal[empty].view(np.uint32))
        return kernel.InstancePixelView(*actual)

    return compare


def test_corner(check):
    labels = np.full((1, 1, 3, 5), -1, np.int32)
    labels[..., -1, -1] = 0
    result = check(labels, np.ones(labels.shape, np.float32), [0], [0])
    assert_array_equal(result.bbox[0, 0, 0], [4, 2, 5, 3])


def test_split_and_runtime_remap(check):
    labels = np.array([[[[0, 1, 1, 2], [3, 1, -1, 2], [0, 1, 1, 2]]]], np.int32)
    depth = np.arange(1, 13, dtype=np.float32).reshape(labels.shape)
    first = check(labels, depth, [42, 9, 42, -1], [9, 42, 42, 0])
    assert_array_equal(first.bbox[0, 0, 1], [0, 0, 4, 3])
    second = check(labels, depth, [42, 9, 9, 0], [42, 9, 0, 9])
    assert_array_equal(second.pixel_count[0, 0], [2, 8, 1, 8])


@pytest.mark.parametrize('owners', [[], [7, -1, 0]])
def test_background(check, owners):
    labels = np.array([[[[-1, -2, 1]], [[2**32, 99, -2**32]]]], np.int64)
    result = check(labels, np.ones(labels.shape, np.float32), owners, [0, 7])
    assert not result.pixel_count.any()


def test_missing_depth(check):
    labels = np.array([[[[1, 1, 1, 1], [0, 0, 0, 0]]]], np.int32)
    depth = np.array([[[[np.nan, np.inf, -1, -np.inf], [2, 0, 5, np.nan]]]], np.float32)
    result = check(labels, depth, [8, 0], [0, 8])
    assert_array_equal(result.pixel_count[0, 0], [4, 4])
    assert_array_equal(result.depth_count[0, 0], [0, 2])


def test_adjacent_wide_ids(check):
    labels = np.array([[[[0, 1, 2, 3, 3, 4]]]], np.int16)
    base = 2**63 - 2
    result = check(labels, np.ones(labels.shape, np.float32), [base, base + 1, -1, 2**32 - 1, 0],
                   [base + 1, 2**32 - 1, base, 0])
    assert_array_equal(result.pixel_count[0, 0], [1, 2, 1, 1])


@pytest.mark.parametrize('shape', [(1, 2, 0, 3), (7, 1, 1, 257), (1, 1, 129, 1)])
def test_extent(check, shape):
    labels = np.zeros(shape, np.int32)
    depth = np.full(shape, 2.5, np.float32)
    result = check(labels, depth, [3], [3, 7])
    assert_array_equal(result.pixel_count[..., 0], shape[2] * shape[3])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_kernel_multicamera(check, nenv):
    rng = np.random.default_rng(180 + nenv)
    labels = rng.integers(-2, 9, size=(nenv, 3, 7, 11), dtype=np.int32)
    depth = rng.uniform(-1, 32, size=labels.shape).astype(np.float32)
    depth[rng.random(labels.shape) < .15] = np.nan
    owners = [4, 0, -1, 4, 2**35 + 1, 0, 2**35]
    queries = [2**35 + 1, 4, 2**35, 0, 4, 12]
    check(labels[::-1], depth[::-1], owners, queries)
