"""Shared float32 comparisons and level-one motion launches.

Compile each physical batch for trn2 and check instruction-simulator outputs.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.render.export.render_motion.reference import MotionFrame, render_motion
from neuron_sim.render.export.render_visibility.reference import render_visibility
from tests.support.chip_probe import resources
from tests.support.compiled import namespace

LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_frame(dtype, ids, nenv=1, ncam=1):
    shape = (nenv, ncam, len(ids))
    return MotionFrame(np.broadcast_to(np.asarray(ids, np.int32), shape).copy(),
                       np.tile(np.eye(4, dtype=dtype), (*shape, 1, 1)),
                       np.full(shape[:2], len(ids), np.int32), np.tile(np.eye(4, dtype=dtype), (nenv, ncam, 1, 1)),
                       np.tile(np.arange(ncam), (nenv, 1)))


def project(data, view, slot, point):
    affine = np.eye(4)
    affine[:3] = data.transform[view][slot, :3]
    clip = data.world_to_clip[view].astype(float) @ affine @ np.append(point, 1.)
    weight = clip[3]
    near = abs(weight) < LIMIT or np.any(abs(abs(clip[:3]) - weight) < LIMIT * (abs(weight) + 1))
    if weight <= 0 or any(value < -weight or value > weight for value in clip[:3]):
        return None, near
    return ((1 + clip[0] / weight) / 2, (1 - clip[1] / weight) / 2), near


def check(current, previous, samples, reset=False):
    dtype = current.transform.dtype
    shape = current.instance_id.shape
    points = np.broadcast_to(np.asarray(samples, dtype), (*shape, np.shape(samples)[-2], 3))
    resets = np.broadcast_to(reset, shape[:1])
    slots = np.full(shape, -1, np.int32)
    now = np.zeros((*points.shape[:-1], 2))
    then = np.zeros_like(now)
    motion = np.zeros_like(now)
    valid = np.zeros(points.shape[:-1], bool)
    threshold = total = 0
    for view in np.ndindex(shape[:2]):
        for dest in range(current.count[view]):
            index = (*view, dest)
            if not resets[view[0]] and previous.camera_id[view] == current.camera_id[view]:
                for source in range(previous.count[view]):
                    if previous.instance_id[view][source] == current.instance_id[index]:
                        slots[index] = source
                        break
            for sample, point in enumerate(points[index]):
                key = (*index, sample)
                end, near_end = project(current, view, dest, point)
                start, near_start = None, False
                if slots[index] >= 0:
                    start, near_start = project(previous, view, slots[index], point)
                total += 1
                threshold += int(near_start or near_end)
                if end is not None:
                    now[key] = end
                if start is not None:
                    then[key] = start
                if start is not None and end is not None:
                    valid[key] = True
                    motion[key] = np.subtract(end, start)

    if dtype == np.float32:
        assert 100 * threshold <= total
    result = render_motion(current, previous, samples, reset)
    np.testing.assert_array_equal(result.previous_slot, slots, strict=True)
    np.testing.assert_array_equal(result.history_valid, valid, strict=True)
    for actual, expected, scale in ((result.current_xy, now, abs(now)), (result.previous_xy, then, abs(then)),
                                    (result.displacement, motion, abs(now) + abs(then))):
        assert actual.dtype == dtype and actual.shape == expected.shape
        if dtype == np.float64:
            np.testing.assert_array_equal(actual, expected)
        else:
            ratio = abs(actual.astype(float) - expected) / (LIMIT * (scale + 1))
            assert np.all(ratio <= 1)
    assert not result.displacement[~valid].any()
    return result


@pytest.mark.parametrize('camera_shift,object_shift', [(0, 0), (.25, 0), (0, -.5), (.25, -.25)])
def test_relative_motion(dtype, camera_shift, object_shift):
    previous = reference_frame(dtype, [0])
    current = reference_frame(dtype, [0])
    current.world_to_clip[..., 1, 3] = camera_shift
    current.transform[..., 1, 3] = object_shift
    result = check(current, previous, [[.125, .25, 0]])
    assert result.history_valid.item()
    np.testing.assert_array_equal(result.displacement.ravel(), [0, -(camera_shift + object_shift) / 2])


def test_repacked_visibility(dtype):
    def pack(ids, positions, enabled):
        matrices = np.tile(np.eye(4, dtype=dtype)[:3], (1, len(ids), 1, 1))
        matrices[..., 0, 3] = positions
        clip = np.eye(4, dtype=dtype)[None, None]
        packed = render_visibility(matrices, np.zeros((len(ids), 6)), clip, ids, 1, 1, enabled)
        return MotionFrame(packed.instance_id, packed.transform, packed.count, clip, np.array([[3]]))

    previous = pack([91, 7, 22, 0], [-.75, .25, .5, -.25], [True, True, False, True])
    current = pack([0, 91, 22, 7], [.5, -.5, .25, 0], [True, False, True, True])
    result = check(current, previous, [[0, 0, 0], [.125, -.25, 0]])
    np.testing.assert_array_equal(result.previous_slot.ravel(), [2, -1, 1, -1])


def test_reset_and_camera_switch(dtype):
    previous = reference_frame(dtype, [3], 7, 2)
    current = reference_frame(dtype, [3], 7, 2)
    current.camera_id[1, 0] = 1
    previous.transform[..., 0, 3] = .5
    result = check(current, previous, [[0, 0, 0]], np.arange(7) % 3 == 0)
    assert not result.history_valid[::3].any()
    assert result.history_valid[1].ravel().tolist() == [False, True]
    assert not result.previous_xy[::3].any()


@pytest.mark.parametrize('axis', range(3))
def test_clip_either_frame(dtype, axis):
    current = reference_frame(dtype, [2])
    previous = reference_frame(dtype, [2])
    current.transform[..., axis, 3] = .5
    samples = np.zeros((5, 3), dtype)
    samples[:, axis] = [-2, -1.25, 0, .75, 1.5]
    result = check(current, previous, samples)
    np.testing.assert_array_equal(result.history_valid.ravel(), [False, False, True, False, False])


def test_perspective_and_behind_camera(dtype):
    current = reference_frame(dtype, [5])
    previous = reference_frame(dtype, [5])
    for data in (current, previous):
        data.world_to_clip[:] = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1.25, -2.25], [0, 0, -1, 0]]
    current.transform[..., :2, :2] = [[0, -2], [.5, 0]]
    previous.transform[..., 2, 3] = -.5
    with np.errstate(divide='raise', invalid='raise'):
        result = check(current, previous, [[1, .25, -3], [0, 0, 2], [0, 0, -12], [0, 0, -.75]])
    np.testing.assert_array_equal(result.history_valid.ravel(), [True, False, False, False])


def test_zero_weight_and_clip_edge(dtype):
    data = reference_frame(dtype, [4])
    data.world_to_clip[..., 2:, :] = [[0, 0, 0, 0], [0, 0, -1, 0]]
    samples = np.zeros((256, 3), dtype)
    samples[:, 2] = -2
    samples[:, 0] = np.arange(256) / 128
    samples[0] = 0
    samples[1, 0] = 2
    with np.errstate(divide='raise', invalid='raise'):
        result = check(data, data, samples)
    assert not result.history_valid[..., 0].any()
    assert result.history_valid[..., 1:].all()


@pytest.mark.parametrize('old,new,ncam', [(0, 3, 1), (2, 0, 1), (2, 3, 0)])
def test_empty_buffers(dtype, old, new, ncam):
    check(reference_frame(dtype, range(new), 1, ncam), reference_frame(dtype, range(old), 1, ncam), [[0, 0, 0]])


def test_mixed_batch(dtype):
    rng = np.random.default_rng(40)
    previous = reference_frame(dtype, [0, 8, 17, 31, 52], 129, 3)
    current = reference_frame(dtype, [31, 0, 8, 900001], 129, 3)
    for data in (previous, current):
        data.instance_id[:] = rng.permuted(data.instance_id, axis=-1)
        data.count[:] = rng.integers(1, data.instance_id.shape[-1] + 1, data.count.shape)
        data.transform[..., :3, 3] = rng.integers(-8, 9, (*data.instance_id.shape, 3)) / 8
        data.world_to_clip[..., :2, 3] = rng.integers(-6, 7, (129, 3, 2)) / 8
        data.world_to_clip[..., 3, 2] = .125
        data.world_to_clip[..., 3, 3] = 1.5
    current.camera_id[::5, 2] = 7
    samples = rng.integers(-10, 11, (*current.instance_id.shape, 3, 3)).astype(dtype) / 32 + 1 / 64
    result = check(current, previous, samples, np.arange(129) % 7 == 1)
    assert result.history_valid[-1].any()


@pytest.mark.parametrize('duplicate_old', [False, True])
def test_ambiguous_identity(dtype, duplicate_old):
    current = reference_frame(dtype, [3, 7])
    previous = reference_frame(dtype, [7, 3])
    (previous if duplicate_old else current).instance_id[:] = 3
    with pytest.raises(ValueError, match='duplicate'):
        render_motion(current, previous, [[0, 0, 0]])


CASES = ('swap', 'static', 'camera', 'object', 'visibility', 'switch', 'reset', 'nonfinite', 'perspective',
         'clip_x', 'clip_y', 'clip_z', 'edge', 'empty_history', 'empty_current', 'empty_views', 'mixed', 'grouped')


def kernel_frame(ids, envs=1, cameras=1, rows=4):
    shape = envs, cameras, len(ids)
    return MotionFrame(np.broadcast_to(np.array(ids, np.int32), shape).copy(),
                       np.tile(np.eye(4, dtype=np.float32)[:rows], (*shape, 1, 1)),
                       np.full(shape[:2], len(ids), np.int32),
                       np.tile(np.eye(4, dtype=np.float32), (*shape[:2], 1, 1)),
                       np.tile(np.arange(cameras, dtype=np.int32), (envs, 1)))


def scene(case):
    envs = 129 if case == 'mixed' else 7 if case in ('grouped', 'reset', 'switch', 'visibility', 'nonfinite') else 1
    cameras = 0 if case == 'empty_views' else 3 if envs > 1 else 1
    current = kernel_frame([16777217, 0, 16777216, 91], envs, cameras, 3)
    previous = kernel_frame([0, 16777216, 2147483647, 16777217, 37], envs, cameras)
    points = np.array([[0, .25, -.125], [.125, -.25, .25]], np.float32)
    reset = False
    if case == 'swap':
        previous.transform[..., 0, 3] = [-.25, .5, .125, -.5, 0]
        current.transform[..., 1, 3] = [.25, -.125, .5, -.25]
    elif case == 'camera':
        current.world_to_clip[..., 0, 3] = .25
    elif case == 'object':
        previous.transform[..., 1, 3] = -.375
    elif case == 'visibility':
        current.count[:] = [0, 2, 4]
        previous.count[:] = [5, 3, 1]
        previous.transform[:, 1, 3:] = np.nan
    elif case == 'switch':
        current.camera_id[:, :2] = [1, 0]
        current.camera_id[1, 0], previous.camera_id[1, 0] = 16777216, 16777217
    elif case == 'reset':
        reset = np.arange(envs) % 2 == 0
    elif case == 'nonfinite':
        points = np.vstack((points, [[np.nan, 0, 0], [0, np.inf, 0], [0, 0, -np.inf]])).astype(np.float32)
        previous.transform[1, 1, 3, 0, 3] = np.nan
        current.world_to_clip[2, 0, 1, 3] = np.nan
        current.transform[3, 2, 1, 2, 3] = np.inf
    elif case == 'perspective':
        for record in (current, previous):
            record.world_to_clip[:] = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1.25, -2.25], [0, 0, -1, 0]]
        current.transform[..., :2, :2] = [[0, -2], [.5, 0]]
        previous.transform[..., 2, 3] = -.5
        points = [[1, .25, -3], [0, 0, 2], [0, 0, -12], [0, 0, -.75]]
    elif case.startswith('clip_'):
        axis = 'xyz'.index(case[-1])
        current.transform[..., axis, 3] = .5
        points = np.zeros((5, 3), np.float32)
        points[:, axis] = [-2, -1.25, 0, .75, 1.5]
    elif case == 'edge':
        current = previous = kernel_frame([5])
        current.world_to_clip[..., 2:, :] = [[0, 0, 0, 0], [0, 0, -1, 0]]
        points = np.zeros((256, 3), np.float32)
        points[1:, 2] = -2
        points[1, 0] = 2
    elif case == 'empty_history':
        previous = kernel_frame([])
    elif case == 'empty_current':
        current = kernel_frame([])
    elif case in ('mixed', 'grouped'):
        rng = np.random.default_rng(140 + envs)
        for record in (current, previous):
            record.instance_id[:] = rng.permuted(record.instance_id, axis=-1)
            record.count[:] = rng.integers(1, record.instance_id.shape[-1] + 1, record.count.shape)
            record.count[-1] = record.instance_id.shape[-1]
            record.transform[..., :3, :] = rng.uniform(-.8, .8, record.transform[..., :3, :].shape)
            record.world_to_clip[..., :3, :] = rng.uniform(-.6, .6, record.world_to_clip[..., :3, :].shape)
            record.world_to_clip[..., 3, :] = [.1, -.125, .2, 1.375]
        current.camera_id[::5, 1] = 42
        reset = np.arange(envs) % 7 == 3
        points = rng.uniform(-.5, .5, (*current.instance_id.shape, 3, 3)).astype(np.float32)
    return current, previous, points, reset


def reference(args):
    current, previous, samples, _ = args
    with np.errstate(invalid='ignore'):
        expected = render_motion(*args)
        valid = np.arange(current.instance_id.shape[2]) < current.count[..., None]
        points = np.broadcast_to(np.asarray(samples, np.float32), (*expected.history_valid.shape, 3))
        near = np.zeros_like(expected.history_valid)
        for record in (current, previous):
            indices = np.nonzero(valid if record is current else expected.previous_slot >= 0)
            slots = indices[2] if record is current else expected.previous_slot[indices]
            matrix = record.transform[indices[0], indices[1], slots, :3]
            world = points[indices] @ matrix[:, :, :3].transpose(0, 2, 1) + matrix[:, None, :, 3]
            clip = record.world_to_clip[indices[:2]]
            coords = world @ clip[:, :, :3].transpose(0, 2, 1) + clip[:, None, :, 3]
            weight = coords[..., 3:]
            edge = abs(abs(coords[..., :3]) - weight) < LIMIT * (abs(weight) + 1)
            near[indices] |= (abs(weight[..., 0]) < LIMIT) | edge.any(axis=-1)
    total = valid.sum() * points.shape[-2]
    assert near.sum() * 100 <= total
    return expected


def compare(actual, expected):
    for name, result, target in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype
        if target.dtype != np.float32:
            np.testing.assert_array_equal(result, target, strict=True, err_msg=name)
            continue
        value = target.astype(np.float64)
        scale = abs(value)
        if name == 'displacement':
            scale = abs(expected.current_xy.astype(float)) + abs(expected.previous_xy.astype(float))
            np.testing.assert_array_equal(result[~expected.history_valid], 0.)
        else:
            fixed = (target == 0) | (target == 1)
            np.testing.assert_array_equal(result[fixed], target[fixed])
        error = abs(result - value)
        ratio = error / (LIMIT * (scale + 1))
        assert np.all(ratio <= 1), name


def check_readback(case, actual, expected):
    compare(actual, expected)
    if case == 'swap':
        np.testing.assert_array_equal(actual.previous_slot.ravel(), [3, 0, 1, -1])
        wrong = actual.previous_slot.copy()
        wrong[0, 0, 0] = 0
        with pytest.raises(AssertionError, match='previous_slot'):
            compare(actual._replace(previous_slot=wrong), expected)
    if case == 'mixed':
        assert actual.history_valid[-1].any()


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
@pytest.mark.filterwarnings('ignore:invalid value encountered in (multiply|add):RuntimeWarning:nki._backends.simulator')
def test_motion(case):
    import nki

    from neuron_sim.render.export.render_motion import kernel as motion

    args = scene(case)
    expected = reference(args)
    with patch.object(nki, 'simulate', wraps=nki.simulate) as simulate, np.errstate(invalid='ignore'):
        if case == 'grouped':
            spec, data = motion.bind(*args)
            result = motion.build(spec, G=2).simulate(data)
            actual = motion.RenderMotion(*(getattr(result, name) for name in expected._fields))
        else:
            actual = motion.render_motion(*args)
        assert simulate.call_count == (len(args[0].count) + 127) // 128
    check_readback(case, actual, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('old', [False, True])
def test_duplicate_active_id(old):
    from neuron_sim.render.export.render_motion import kernel as motion

    current, previous, points, _ = scene('swap')
    (previous if old else current).instance_id[..., :2] = 0
    with pytest.raises(ValueError, match='duplicate'):
        motion.bind(current, previous, points)


@pytest.mark.simulator
def test_reuse_across_frames():
    from neuron_sim.render.export.render_motion import kernel as motion

    first, second, third = (kernel_frame(ids, 7, 2) for ids in ([1, 2, 3], [3, 1, 2], [2, 3, 4]))
    second.transform[..., 1, 3] = [.25, -.25, .5]
    third.camera_id[1, 0] = 1
    third.world_to_clip[:, 1, 0, 3] = .375
    third.count[2, 1] = 1
    points = [[0, 0, 0]]
    spec, _ = motion.bind(second, first, points)
    kernel = motion.build(spec)
    for args in ((second, first, points, False), (third, second, points, np.arange(7) == 3)):
        _, data = motion.bind(*args)
        result = kernel.simulate(data)
        compare(motion.RenderMotion(*(getattr(result, name) for name in motion.BINDING.writes)), reference(args))


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled_motion(case, tmp_path):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export.render_motion import kernel as motion

    args = scene(case)
    expected = reference(args)
    spec, data = motion.bind(*args)
    kernel = motion.build(spec, G=2 if case == 'grouped' else 1)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    compile_trn2 = namespace()['compile_trn2']
    batches = []
    for index, inputs in enumerate(kernel.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        report = resources(folder)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
        assert report['instructions']['DMA'] == kernel.instructions['DMA']
        batches.append(outputs)
    assert len(batches) == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    values = []
    for name, chunks, target in zip(expected._fields, zip(*batches, strict=True), expected, strict=True):
        physical = np.concatenate(chunks).reshape(-1, *getattr(data, name).shape[1:])
        padding = physical[data.nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(physical[0], padding.shape))
        actual = physical[tuple(slice(dim) for dim in target.shape)]
        if name == 'history_valid':
            np.testing.assert_array_equal(actual, target.astype(np.int32), strict=True)
            actual = actual.astype(bool)
        values.append(actual)
    check_readback(case, motion.RenderMotion(*values), expected)
