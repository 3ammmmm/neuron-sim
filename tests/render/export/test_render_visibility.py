"""Compare all five reference outputs on real NKI and compiled trn2 batches."""

from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.render.export.render_visibility.reference import render_visibility
from tests.support.chip_probe import resources
from tests.support.compiled import namespace

SIGNS = np.array(list(product((-1., 1.), repeat=3)))
PERSPECTIVE = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1.25, -2.25], [0, 0, -1, 0]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check_scene(transform, bounds, clip, ids, layers, cameras, enabled):
    nenv, ninstance = transform.shape[:2]
    ncam = clip.shape[1]
    corners = bounds[:, None, :3].astype(float) + bounds[:, None, 3:] * SIGNS
    homogeneous = np.concatenate((corners, np.ones((ninstance, 8, 1))), axis=-1)
    world = homogeneous @ transform[..., :3, :].astype(float).swapaxes(-1, -2)
    low, high = world.min(axis=2), world.max(axis=2)
    expected_bounds = np.concatenate(((low + high) / 2, (high - low) / 2), axis=-1)
    box = np.where(SIGNS > 0, high[:, :, None], low[:, :, None])
    vertices = np.concatenate((box, np.ones((nenv, ninstance, 8, 1))), axis=-1)
    mask = np.zeros((nenv, ncam, ninstance), bool)
    expected_ids = np.full(mask.shape, -1, np.int32)
    matrices = np.zeros((*mask.shape, *transform.shape[-2:]), transform.dtype)
    counts = np.zeros((nenv, ncam), np.int32)
    for env, camera in np.ndindex(nenv, ncam):
        projected = vertices[env] @ clip[env, camera].T
        xyz, weight = projected[..., :3], projected[..., 3:]
        inside = ((xyz >= -weight).any(axis=1) & (xyz <= weight).any(axis=1)).all(axis=1)
        for source in range(ninstance):
            if inside[source] and enabled[env, source] and layers[source] & cameras[env, camera]:
                mask[env, camera, source] = True
                dest = counts[env, camera]
                expected_ids[env, camera, dest] = ids[env, source]
                matrices[env, camera, dest] = transform[env, source]
                counts[env, camera] += 1

    result = render_visibility(transform, bounds, clip, ids, layers, cameras, enabled)
    expected = (expected_bounds.astype(transform.dtype), mask, expected_ids, matrices, counts)
    for actual, reference in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, reference, strict=True)
    return result


@pytest.mark.parametrize('axis,sign', list(product(range(3), (-1, 1))))
def test_touch_cross_and_miss_each_plane(dtype, axis, sign):
    transform = np.tile(np.eye(4, dtype=dtype), (1, 4, 1, 1))
    transform[0, :, axis, 3] = sign * np.array([1.5, 1.25, 1.75, 1])
    bounds = np.zeros((4, 6), dtype)
    bounds[:3, axis + 3] = .5
    result = check_scene(transform, bounds, np.eye(4, dtype=dtype)[None, None], np.array([[8, 5, 6, 0]]),
                         np.ones(4, int), np.ones((1, 1), int), np.ones((1, 4), bool))
    np.testing.assert_array_equal(result.instance_id[0, 0], [8, 5, 0, -1])


@pytest.mark.parametrize(('center', 'extent', 'visible'), [
    ((0, 0, 0), (2, 2, 2), True),
    ((0, 0, -.75), (.25, .25, .5), True),
    ((0, 0, -.5), (.25, .25, .25), False),
    ((0, 0, 3), (1, 1, 1), False),
    ((0, 0, -10), (1, 1, 1), True),
    ((0, 0, -11), (1, 1, 1), False),
    ((5, 0, -3), (1, .5, 1), True),
    ((5.25, 0, -3), (1, .5, 1), False),
    ((12, 0, -4), (32, 32, .25), True),
])
def test_perspective(dtype, center, extent, visible):
    transform = np.eye(4, dtype=dtype)[None, None, :3]
    transform[0, 0, :, 3] = center
    bounds = np.array([[0, 0, 0, *extent]], dtype)
    result = check_scene(transform, bounds, PERSPECTIVE.astype(dtype)[None, None], np.array([[12]]),
                         np.array([1]), np.array([[1]]), np.array([[True]]))
    assert result.visible.item() == visible


@pytest.mark.parametrize('nenv,ncam,ninstance', [(1, 2, 0), (7, 0, 3), (7, 3, 131), (129, 3, 13)])
def test_batched_affine_bounds_and_cameras(dtype, nenv, ncam, ninstance):
    rng = np.random.default_rng(36)
    transform = np.tile(np.eye(4, dtype=dtype), (nenv, ninstance, 1, 1))
    transform[..., :3, :3] = rng.integers(-8, 9, (nenv, ninstance, 3, 3)) / 4
    transform[..., :3, 3] = rng.integers(-12, 13, (nenv, ninstance, 3))
    bounds = rng.integers(-4, 5, (ninstance, 6)).astype(dtype) / 4
    bounds[:, 3:] = abs(bounds[:, 3:])
    view = np.tile(np.eye(4, dtype=dtype), (nenv, ncam, 1, 1))
    view[..., :3, 3] = rng.integers(-5, 6, (nenv, ncam, 3))
    view[:, 1:, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    view[:, 2:, :3, :3] = [[0, -1, 0], [0, 0, 1], [-1, 0, 0]]
    clip = PERSPECTIVE.astype(dtype) @ view
    ids = rng.permutation(nenv * ninstance).reshape(nenv, ninstance)
    layers = rng.integers(0, 8, ninstance)
    cameras = rng.integers(0, 8, (nenv, ncam))
    enabled = rng.random((nenv, ninstance)) > .25
    check_scene(transform, bounds, clip, ids, layers, cameras, enabled)


def test_stable_packing_and_frame_tail(dtype):
    transform = np.tile(np.eye(4, dtype=dtype), (1, 5, 1, 1))
    transform[0, :, 0, 3] = np.arange(5) / 8
    transform[0, 3, :3, :3] = [[0, -2, 0], [-.5, 0, 0], [0, 0, 3]]
    bounds = np.tile(np.array([.25, .125, 0, .25, .25, .25], dtype), (5, 1))
    clip = np.tile(np.eye(4, dtype=dtype), (1, 3, 1, 1))
    args = (transform, bounds, clip, [91, 3, 18, 2, 50], [1, 2, 1, 6, 4], [7, 2, 4])
    first = render_visibility(*args, True)
    np.testing.assert_array_equal(first.count, [[5, 2, 2]])
    np.testing.assert_array_equal(first.instance_id[0, 1], [3, 2, -1, -1, -1])
    np.testing.assert_array_equal(first.instance_id[0, 2], [2, 50, -1, -1, -1])
    transform[0, 4, 0, 3] = 10
    second = render_visibility(*args, [False, True, False, True, True])
    np.testing.assert_array_equal(second.count, [[2, 2, 1]])
    np.testing.assert_array_equal(second.instance_id[0, 0], [3, 2, -1, -1, -1])
    np.testing.assert_array_equal(second.transform[0, 0, :2], transform[0, [1, 3]])
    np.testing.assert_array_equal(second.transform[0, 0, 2:], 0)
    assert first.transform[0, 0, 4, 0, 3] == .5


def scene(envs=1, rows=4, instances=5, cameras=2):
    transform = np.tile(np.eye(4, dtype=np.float32)[:rows], (envs, instances, 1, 1))
    transform[..., 0, 3] = np.arange(instances) / 8
    bounds = np.zeros((instances, 6), np.float32)
    clip = np.tile(np.eye(4, dtype=np.float32), (envs, cameras, 1, 1))
    ids = np.arange(envs * instances, dtype=np.int32).reshape(envs, instances)[:, ::-1] + 16777217
    return (transform, bounds, clip, ids, np.ones(instances, np.uint32), np.ones((envs, cameras), np.uint32),
            np.ones((envs, instances), bool))


def compare(name, actual, reference):
    assert actual.shape == reference.shape and actual.dtype == reference.dtype
    if reference.dtype != np.float32 or name == 'transform':
        np.testing.assert_array_equal(actual, reference, strict=True, err_msg=name)
        return
    finite = np.isfinite(reference)
    np.testing.assert_array_equal(actual[~finite], reference[~finite])
    ratio = np.zeros(reference.shape, np.float64)
    values = reference[finite].astype(np.float64)
    ratio[finite] = np.abs(actual[finite] - values) / (np.abs(values) + 1)
    if ratio.size:
        location = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[location] <= 16 * np.finfo(np.float32).eps, location


@pytest.fixture(params=[pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    import nki
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export.render_visibility import kernel as visibility

    def check(args, group=1):
        with np.errstate(invalid='ignore'):
            expected = render_visibility(*args)
        if request.param == 'level1' and group == 1:
            with patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
                result = visibility.render_visibility(*args)
            assert simulate.call_count == (len(args[0]) + 127) // 128
            for name, actual, reference in zip(expected._fields, result, expected, strict=True):
                compare(name, actual, reference)
            return result

        spec, data = visibility.bind(*args)
        kernel = visibility.build(spec, G=group)
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        batches = []
        for inputs in kernel.batches(data):
            if request.param == 'level1':
                outputs = kernel.simulate_batch(*inputs)
            else:
                folder = tmp_path_factory.mktemp('visibility')
                compiler = namespace()
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    neff, outputs = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                                             simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
                report = resources(folder)
                assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
                assert report['instructions']['DMA'] == kernel.instructions['DMA']
            batches.append(outputs)
        assert len(batches) == (data.nenv + 128 * group - 1) // (128 * group)
        result = []
        for name, parts, reference in zip(expected._fields, zip(*batches, strict=True), expected, strict=True):
            host = getattr(data, name)
            physical = np.concatenate(parts).reshape(-1, *host.shape[1:])
            padding = physical[data.nenv:]
            np.testing.assert_array_equal(padding, np.broadcast_to(physical[0], padding.shape))
            actual = physical[tuple(slice(length) for length in reference.shape)]
            if name == 'visible':
                compare(name, actual, reference.astype(np.int32))
                actual = actual.astype(bool)
            else:
                compare(name, actual, reference)
            result.append(actual)
        return visibility.RenderVisibility(*result)

    return check


@pytest.mark.parametrize('axis,sign', list(product(range(3), (-1, 1))))
def test_six_faces(run, axis, sign):
    args = scene()
    args[0][0, :, axis, 3] = sign * np.array([1.75, 1.5, 1.25, 1., 2.])
    args[1][:3, 3 + axis] = .5
    args[2][0, 1, axis, 3] = -sign * .5
    frame = run(args)
    np.testing.assert_array_equal(frame.visible[0, 0], [False, True, True, True, False])
    np.testing.assert_array_equal(frame.count, [[3, 4]])


def test_camera_refresh_and_empty_tail(run):
    args = scene(7)
    full = run(args)
    args[2][:, 0, 0, 3] = .75
    args[2][:, 1, 0, 3] = -1.5
    partial = run(args)
    args[2][:, :, 1, 3] = 2
    empty = run(args)
    np.testing.assert_array_equal(full.count, 5)
    np.testing.assert_array_equal(partial.count[0], [3, 1])
    np.testing.assert_array_equal(empty.instance_id, -1)
    np.testing.assert_array_equal(empty.transform, 0)


def test_layer_and_enable_switch(run):
    args = scene(7)
    args[3][0] = [0, 2147483647, 9, 9, 23]
    args[4][:] = [1, 0x80000000, 3, 0x80000002, 0]
    args[5][:] = [0x80000000, 2]
    args[6][1::2, 3] = False
    first = run(args)
    args[5][:] = [1, 0]
    second = run(args)
    np.testing.assert_array_equal(first.instance_id[0, 0], [2147483647, 9, -1, -1, -1])
    np.testing.assert_array_equal(second.instance_id[0, 0], [0, 9, -1, -1, -1])


def test_high_layer_bits(run):
    """Bits 32 to 63 of unsigned and signed layer masks take part in the layer test."""
    args = list(scene(7))
    args[4] = np.array([1 << 40, 1 << 63, 1 | 1 << 32, 1 << 31, 0], np.uint64)
    args[5] = np.tile(np.array([1 << 40, 1 << 63 | 1], np.uint64), (7, 1))
    unsigned = run(tuple(args))
    np.testing.assert_array_equal(unsigned.visible[:, 0], np.tile([True, False, False, False, False], (7, 1)))
    np.testing.assert_array_equal(unsigned.visible[:, 1], np.tile([False, True, True, False, False], (7, 1)))
    args[4] = np.array([-1, 1 << 40, -(1 << 63), 1 << 33, 2], np.int64)
    args[5] = np.tile(np.array([1 << 40, -(1 << 63)], np.int64), (7, 1))
    signed = run(tuple(args))
    np.testing.assert_array_equal(signed.count, np.tile([2, 2], (7, 1)))
    np.testing.assert_array_equal(signed.visible[0, 0], [True, True, False, False, False])
    np.testing.assert_array_equal(signed.visible[0, 1], [True, False, True, False, False])


def test_perspective_and_broadcast(run):
    transform, _, clip, *_ = scene(7, rows=3)
    transform[..., 0, 3] = [0, 0, 5, 5.25, 12]
    transform[..., 2, 3] = [0, -.75, -3, -3, -4]
    clip[:, 0] = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1.25, -2.25], [0, 0, -1, 0]]
    bounds = np.zeros((5, 6), np.float32)
    bounds[:, 3:] = [[2, 2, 2], [.25, .25, .5], [1, .5, 1], [1, .5, 1], [32, 32, .25]]
    frame = run((transform, bounds, clip, [9, 5, 1, 7, 2], 1, [1, 1], True))
    np.testing.assert_array_equal(frame.visible[0, 0], [True, True, True, False, True])


@pytest.mark.parametrize('envs,rows,group', [(129, 4, 1), (7, 3, 2)])
def test_dynamic_affine(run, envs, rows, group):
    rng = np.random.default_rng(136 + rows)
    args = scene(envs, rows, instances=9, cameras=3)
    transform, _, clip, ids, layers, cameras, enabled = args
    transform[..., :3, :] = rng.uniform(-2, 2, transform[..., :3, :].shape)
    bounds = rng.uniform(-.5, .5, (envs, 9, 6)).astype(np.float32)
    bounds[..., 3:] = np.abs(bounds[..., 3:])
    clip[..., :3, :] = rng.uniform(-1, 1, clip[..., :3, :].shape)
    layers[:] = rng.integers(1, 16, 9)
    cameras[:] = rng.integers(0, 16, (envs, 3))
    enabled[:] = rng.random((envs, 9)) > .25
    enabled[-1] = True
    cameras[-1, 0] = 15
    clip[-1, 0] = np.diag([.125, .125, .125, 1])
    frame = run((transform, bounds, clip, ids, layers, cameras, enabled), group)
    np.testing.assert_array_equal(frame.instance_id[-1, 0], ids[-1])


@pytest.mark.filterwarnings('ignore:invalid value encountered in multiply:RuntimeWarning:nki._backends.simulator')
def test_nonfinite_isolation(run):
    args = scene(7)
    args[0][2, 1, 0, 3] = np.nan
    args[0][4, 3, 2, 3] = np.inf
    args[0][5, 2, 3, 1] = -np.inf
    args[2][6, 0, 2, 3] = np.nan
    frame = run(args)
    np.testing.assert_array_equal(frame.count[:, 0], [5, 5, 4, 5, 4, 5, 0])
    assert np.isneginf(frame.transform[5, 0, 2, 3, 1])


@pytest.mark.parametrize('instances,cameras', [(0, 2), (5, 0)])
def test_empty_axis(run, instances, cameras):
    frame = run(scene(7, instances=instances, cameras=cameras))
    assert frame.visible.shape == (7, cameras, instances)
    np.testing.assert_array_equal(frame.count, 0)
