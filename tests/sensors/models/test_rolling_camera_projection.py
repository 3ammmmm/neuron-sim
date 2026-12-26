from pathlib import Path

import numpy as np
import pytest

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.sensors.models.rolling_camera_projection.reference import run
from neuron_sim.sensors.models.rolling_camera_projection.reference import run as reference
from tests.support import compiled as compiled_support

LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def poses(dtype, environments=1, count=1):
    result = np.zeros((environments, count, 2, 7), dtype)
    result[..., 3] = 1
    return result


def check(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    assert np.isfinite(actual).all()
    limit = LIMIT if dtype == np.float32 else 64 * np.finfo(np.float64).eps
    ratio = abs(actual.astype(float) - expected) / (limit * (abs(expected) + 1))
    assert np.all(ratio <= 1), ratio.max()


def check_mask(result, depth, near):
    if result.depth.dtype == np.float32:
        threshold = np.count_nonzero(abs(depth - near) < LIMIT * (abs(near) + 1))
        assert 100 * threshold <= depth.size
    np.testing.assert_array_equal(result.valid, depth > near, strict=True)
    assert not result.xy[~result.valid].any() and not result.depth[~result.valid].any()


@pytest.mark.parametrize('camera_speed,object_speed', [(0, 0), (1, 0), (0, 1), (1, -1)])
def test_linear_motion(dtype, camera_speed, object_speed):
    camera, body = poses(dtype), poses(dtype)
    camera[..., 1, :3] = np.array([1, -.5, .25]) * camera_speed
    body[..., 1, :3] = np.array([.5, .25, 1]) * object_speed
    result = run(camera, body, [[1, 2, -4]], [64, 32, 80, 60], 5)
    time = np.array([0, .25, .5, .75, 1]).reshape(1, 1, 5)
    check(result.time, time, dtype)
    check(result.cam_pos, time[..., None] * [1, -.5, .25] * camera_speed, dtype)
    sample = time[..., None, None]
    world = [1, 2, -4] + sample[..., None] * [.5, .25, 1] * object_speed
    check(result.world, world, dtype)
    depth = 4 + sample * (.25 * camera_speed - object_speed)
    horizontal = 1 + sample * (.5 * object_speed - camera_speed)
    vertical = 2 + sample * (.25 * object_speed + .5 * camera_speed)
    check_mask(result, depth, 0.)
    check(result.depth, depth, dtype)
    check(result.xy, np.stack((80 + 64 * horizontal / depth, 60 - 32 * vertical / depth), -1), dtype)


@pytest.mark.parametrize('height,span,nenv', [(7, .75, 129), (4, 0., 7), (1, .5, 1), (9, .75, 1)])
def test_axis_motion_opposite_readout(dtype, height, span, nenv):
    camera, body = poses(dtype, nenv, 2), poses(dtype, nenv, 2)
    camera[:, :, :, 0] = np.arange(nenv)[:, None, None] / 256
    camera[:, 1, :, 1] = .25
    body[:, :, :, 2] = np.array([-5., -6.])[None, :, None]
    body[:, :, 1, 1] = [.5, -.25]
    camera[..., 3] = np.cos([-.125, .25])
    camera[..., 5] = np.sin([-.125, .25])
    body[..., 3] = np.cos([.25, 1.5])
    body[..., 6] = np.sin([.25, 1.5])
    body[:, 1, 1, 3:] *= -2
    camera[:, 1, 1, 3:] *= -1
    local = np.array([[[1, 0, 0], [0, .5, .25]], [[-.5, 1, 0], [0, 0, -1]]], dtype)
    lens = [[80, 90, 150, 100], [120, 75, 160, 120]]
    result = run(camera, body, local, lens, height, offset=[.125, .25], span=span, direction=[1, -1])
    time = np.empty((nenv, 2, height))
    rotation = np.zeros((*time.shape, 4))
    world = np.empty((*time.shape, 2, 2, 3))
    depth = np.empty(world.shape[:-1])
    xy = np.empty((*depth.shape, 2))
    for view, row in np.ndindex(2, height):
        scan = height - 1 - row if view else row
        fraction = (.25 if view else .125) + span * (scan / (height - 1) if height > 1 else .5)
        time[:, view, row] = fraction
        yaw = -.25 + .75 * fraction
        roll = .5 + 2.5 * fraction
        rotation[:, view, row] = [np.cos(yaw / 2), 0, np.sin(yaw / 2), 0]
        model = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
        inverse = np.array([[np.cos(yaw), 0, -np.sin(yaw)], [0, 1, 0], [np.sin(yaw), 0, np.cos(yaw)]])
        origin = np.array([[0, .5 * fraction, -5], [0, -.25 * fraction, -6]])
        transformed = local @ model.T + origin[:, None]
        world[:, view, row] = transformed
        relative = transformed - camera[:, view, 0, None, None, :3]
        horizontal, vertical, optical = np.moveaxis(relative @ inverse.T, -1, 0)
        depth[:, view, row] = -optical
        fx, fy, cx, cy = lens[view]
        xy[:, view, row, ..., 0] = cx - fx * horizontal / optical
        xy[:, view, row, ..., 1] = cy + fy * vertical / optical
    check(result.time, time, dtype)
    check(result.cam_quat, rotation, dtype)
    check(result.world, world, dtype)
    check_mask(result, depth, 0.)
    check(result.depth, depth, dtype)
    check(result.xy, xy, dtype)


def test_noncommuting_camera_endpoints(dtype):
    camera, body = poses(dtype), poses(dtype)
    camera[0, 0, 0, 3:] = [1, 1, 0, 0]
    camera[0, 0, 1, 3:] = [-.5, -.5, -.5, -.5]
    result = run(camera, body, [[1, 3, 1]], [2, 4, 8, 6], 3)
    root = np.sqrt(.5)
    middle = np.array([np.cos(np.pi / 8)] * 2 + [np.sin(np.pi / 8)] * 2) * root
    check(result.cam_quat[0, 0], np.array([[root, root, 0, 0], middle, [.5] * 4]), dtype)
    np.testing.assert_array_equal(result.cam_quat[0, 0, -1], [.5] * 4)
    depth = np.array([3., 2 * root, -1.]).reshape(1, 1, 3, 1, 1)
    check_mask(result, depth, 0.)
    check(result.depth, np.maximum(depth, 0), dtype)
    check(result.xy[0, 0, :, 0, 0], np.array([[8 + 2 / 3, 6 - 4 / 3], [12, 6 - 2 / root], [0, 0]]), dtype)


def test_near_crossing(dtype):
    camera, body = poses(dtype, count=2), poses(dtype)
    body[..., 1, 2] = 1
    points = np.zeros((128, 3), dtype)
    points[:, 2] = -np.arange(128) / 8
    points[:, :2] = [.5, -.25]
    result = run(camera, body, points, [8, 4, 10, 5], 3, near=[.5, 1.])
    near = np.array([.5, 1.]).reshape(1, 2, 1, 1, 1)
    depth = np.arange(128) / 8 - np.array([0., .5, 1.]).reshape(1, 1, 3, 1, 1)
    depth = np.repeat(depth, 2, axis=1)
    check_mask(result, depth, near)
    check(result.depth, np.where(depth > near, depth, 0), dtype)
    expected = np.zeros((*depth.shape, 2))
    expected[depth > near] = [10, 5] + [4, 1] / depth[depth > near, None]
    check(result.xy, expected, dtype)


@pytest.mark.parametrize('endpoint,bad', [(0, np.nan), (1, np.inf), (1, 0.)])
def test_invalid_pose_isolation(dtype, endpoint, bad):
    camera, body = poses(dtype, 2, 2), poses(dtype, 2, 2)
    camera[0, 1, endpoint, 3] = bad
    body[1, 0, endpoint, 3 if bad == 0 else 1] = bad
    with np.errstate(all='raise'):
        result = run(camera, body, [[1, 0, -2], [np.nan, 0, -1]], [2, 2, 1, 1], 3)
    valid = np.zeros((2, 2, 3, 2, 2), bool)
    valid[0, 0, :, :, 0] = True
    valid[1, :, :, 1, 0] = True
    np.testing.assert_array_equal(result.valid, valid, strict=True)
    assert all(np.isfinite(field).all() for field in result)
    assert not result.cam_quat[0, 1].any() and not result.world[1, :, :, 0].any()
    np.testing.assert_array_equal(result.xy, valid[..., None] * [2, 1])
    np.testing.assert_array_equal(result.depth, valid * 2)


@pytest.mark.parametrize('options', [dict(span=-1), dict(direction=0), dict(offset=.5), dict(near=-1)])
def test_invalid_readout(options):
    camera = poses(np.float32)
    with pytest.raises(ValueError):
        run(camera, camera, [[0, 0, -1]], [1, 1, 0, 0], 3, **options)


CASES = ('static', 'reverse', 'global', 'single', 'dynamic', 'multi', 'tail', 'clip', 'invalid', 'permuted',
         'halfturn', 'scaled')


def _inputs(case):
    env = 129 if case == 'tail' else (1 if case in ('static', 'single') else 7)
    cameras = 2 if case in ('multi', 'invalid', 'permuted') else 1
    objects = 2 if case in ('dynamic', 'multi', 'invalid') else 1
    height = 1 if case == 'single' else 5
    cam = np.zeros((env, cameras, 2, 7), np.float32)
    obj = np.zeros((env, objects, 2, 7), np.float32)
    cam[..., 3] = obj[..., 3] = 1
    obj[..., 2] = -5
    points = np.broadcast_to(np.array([[1., .5, 0.], [-.25, -.75, -.5]], np.float32), (env, objects, 2, 3)).copy()
    lens = [[80, 75, 135, 120], [100, 95, 165, 145]][:cameras]
    options = {}
    if case != 'static':
        cam[..., 1, :3] = [.5, -.25, .125]
        cam[:, :, :, 0] += np.arange(env)[:, None, None] / 256
        obj[..., 1, 1] = .5
    if case in ('reverse', 'single', 'global'):
        options.update(direction=-1, offset=.125, span=0 if case == 'global' else .75)
    if case in ('multi', 'dynamic', 'permuted', 'tail', 'global'):
        cam[..., 0, 3:] = [1, .1, 0, 0]
        cam[..., 1, 3:] = [-2, 0, -.5, 0]
        obj[..., 1, 3:] = [-.25, 0, 0, -1]
        obj[:, -1, 1, :3] = [-.25, .5, -6.]
        points[:, -1, 1, 0] += np.arange(env) / 128
    if cameras == 2:
        options.update(direction=[1, -1], offset=[0., .125], span=[1., .75])
        cam[:, 1, :, 1] += .75
    if case == 'clip':
        obj[..., 1, 2] = 1.
        options['near'] = 1.25
    if case == 'halfturn':
        height = 7
        cam[..., 0, 3] = 2.**-80
        cam[..., 1, 3:] = [0, 0, 0, 2.**80]
        phase = np.arange(env, dtype=np.float32)[:, None] / 8
        options.update(offset=phase, span=1 - phase, direction=np.where(np.arange(env)[:, None] % 2, -1, 1))
    if case == 'invalid':
        cam[0, 0, 0, 4] = np.nan
        cam[1, 1, 1, 3:] = 0
        obj[2, 1, 0, 0] = np.inf
        obj[3, 0, 1, 3:] = 0
        points[4, 1, 0, 1] = -np.inf
        points[5, 0, 1, 2] = np.nan
    rows = np.broadcast_to(np.arange(height), (env, height)).copy()
    if case == 'permuted':
        rows[::2] = [3, 0, 4, 1, 2]
        rows[1::2] = rows[1::2, ::-1]
    if case == 'scaled':
        scale = np.arange(1, env + 1, dtype=np.float32)[:, None, None]
        cam[..., 0, 3:] = scale * np.array([1., .1, -.2, .3], np.float32)
        cam[..., 1, 3:] = [-.7, .1, -.2, -.1]
        obj[..., 1, 3:] = scale * np.array([.8, .3, .4, -.1], np.float32)
        rows[::2] = [4, 2, 0, 2, 4]
    return (cam, obj, points, lens, height), options, rows


def _compiled(kernel, data, tmp_path):
    from neuron_sim.sensors.models.rolling_camera_projection import kernel as rolling

    compiler = compiled_support.fresh()
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        path, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(path).stat().st_size > 0
        for mask in outputs[-2:]:
            assert mask.dtype == np.int32 and ((mask == 0) | (mask == 1)).all()
        batches.append(outputs)
    result = []
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        host = getattr(data, name)
        raw = np.concatenate(parts).reshape(-1, *host.shape[1:])[:data.nenv]
        result.append(raw.astype(host.dtype, copy=False))
    return rolling.RollingProjection(*result)


def _check(actual, inputs, options, rows):
    expected = reference(*inputs, **options)
    cam, obj, points = inputs[:3]
    bad = ~np.isfinite(points).all(axis=(1, 2, 3))
    for poses in (cam, obj):
        bad |= ~np.isfinite(poses).all(axis=(1, 2, 3)) | (poses[..., 3:] == 0).all(-1).any(axis=(1, 2))
    np.testing.assert_array_equal(actual.bad, bad, strict=True)
    relative = expected.world - expected.cam_pos[..., None, None, :]
    depth = -_math.rotate(relative, _math.quat_inv(expected.cam_quat)[..., None, None, :])[..., 2]
    near = options.get('near', 0.)
    obj_ok = np.isfinite(obj).all(axis=(-2, -1)) & (obj[..., 3:] != 0).any(-1).all(-1)
    world_ok = obj_ok[..., None] & np.isfinite(points).all(-1)
    usable = (expected.cam_quat != 0).any(-1)[..., None, None] & world_ok[:, None, None]
    threshold = np.count_nonzero(usable & (abs(depth - near) < LIMIT * (abs(near) + 1)))
    assert threshold * 100 <= depth.size
    for name in expected._fields:
        target = getattr(expected, name)
        indices = rows.reshape(len(rows), 1, rows.shape[1], *([1] * (target.ndim - 3)))
        target = np.take_along_axis(target, indices, axis=2)
        value = getattr(actual, name)
        if name == 'valid':
            np.testing.assert_array_equal(value, target, strict=True)
            continue
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        ratio = abs(value.astype(float) - target) / (LIMIT * (abs(target.astype(float)) + 1))
        assert ratio.max() <= 1, (name, ratio.max())
        if name == 'time':
            fixed = (target == 0) | (target == 1)
            np.testing.assert_array_equal(value[fixed], target[fixed])
    assert not actual.world[np.broadcast_to(~world_ok[:, None, None], actual.valid.shape)].any()
    invalid_cam = ~(expected.cam_quat != 0).any(-1)
    assert not actual.cam_pos[invalid_cam].any() and not actual.cam_quat[invalid_cam].any()
    assert not actual.xy[~actual.valid].any() and not actual.depth[~actual.valid].any()
    for endpoint in (0, 1):
        fixed = (actual.time == endpoint) & (actual.cam_quat != 0).any(-1)
        position = np.broadcast_to(cam[:, :, None, endpoint, :3], actual.cam_pos.shape)
        np.testing.assert_array_equal(actual.cam_pos[fixed], position[fixed])


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('level', (pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)))
def test_projection(case, level, tmp_path):
    from neuron_sim.sensors.models.rolling_camera_projection import kernel as rolling
    from tests.support import kernel_contract_checks as _testing

    inputs, options, rows = _inputs(case)
    if level == 'nki':
        with _testing.simulator_only():
            result = rolling.run(*inputs, **options, rows=rows)
    else:
        scene, data = rolling.bind(*inputs, **options, rows=rows)
        result = _compiled(rolling.build(scene), data, tmp_path)
    _check(result, inputs, options, rows)


@pytest.mark.simulator
@pytest.mark.parametrize('cameras,objects,points', [(2, 0, 2), (2, 2, 0), (2, 0, 0), (0, 2, 2)])
def test_empty_selection(cameras, objects, points):
    """No bodies, no points or no cameras give empty outputs, with row times and camera poses as on the reference."""
    from neuron_sim.sensors.models.rolling_camera_projection import kernel as rolling
    from tests.support import kernel_contract_checks as _testing

    camera = poses(np.float32, 3, cameras)
    camera[:, :, 1, :3] = [.5, -.25, 1]
    args = (camera, poses(np.float32, 3, objects), np.zeros((points, 3), np.float32), [64, 32, 80, 60], 5)
    options = dict(offset=.125, span=.75, direction=-1)
    expected = reference(*args, **options)
    # Without cameras every output has zero elements: nothing to launch, and the reference must not run.
    with _testing.simulator_only(launch=bool(cameras)):
        result = rolling.run(*args, **options)
    for name in expected._fields:
        value, target = getattr(result, name), getattr(expected, name)
        assert value.shape == target.shape and value.dtype == target.dtype, name
        if target.size and name != 'valid':
            ratio = abs(value.astype(float) - target) / (LIMIT * (abs(target.astype(float)) + 1))
            assert ratio.max() <= 1, (name, ratio.max())
    assert result.bad.shape == (3,) and not result.bad.any()
