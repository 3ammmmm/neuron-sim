
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.sensors.models.rolling_shutter_view.reference import rolling_shutter_view
from neuron_sim.sensors.models.rolling_shutter_view.reference import rolling_shutter_view as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def poses(dtype, nenv=1, count=1):
    pair = np.zeros((nenv, count, 2, 7), dtype)
    pair[..., 3] = 1
    return pair


def check(actual, expected, dtype):
    expected = np.asarray(expected, float)
    assert actual.dtype == dtype and actual.shape == expected.shape
    limit = (16 if dtype == np.float32 else 64) * np.finfo(dtype).eps
    ratio = abs(actual.astype(float) - expected) / (limit * (abs(expected) + 1))
    assert ratio.max() <= 1


def masks(result, covered, visible):
    np.testing.assert_array_equal(result.time_valid, covered, strict=True)
    np.testing.assert_array_equal(result.valid, visible, strict=True)
    assert not result.xy[~visible].any()
    assert not result.depth[~visible].any()


def test_static_markers(dtype):
    camera, body = poses(dtype), poses(dtype)
    camera[..., :3] = [1, -1, 2]
    body[..., :3] = [2, 1, -2]
    points = [[0, 0, 0], [-2, 1, 2], [0, 0, 5], [0, 0, 3.75]]
    result = rolling_shutter_view(camera, body, points, [40, 20, 30, 40], [1, 4], 101, [100, 0, 12],
                                  exposure_start=1.25, line_delay=1 / 64, exposure=.5, near=.5)
    check(result.time, [[[3.0625, 1.5, 1.6875]]], dtype)
    shape = (1, 1, 3, 1, 4)
    masks(result, np.ones(shape[:3], bool), np.broadcast_to([True, True, False, False], shape))
    check(result.depth, np.broadcast_to([4, 2, 0, 0], shape), dtype)
    check(result.xy, np.broadcast_to([[40, 30], [10, 10], [0, 0], [0, 0]], (*shape, 2)), dtype)


@pytest.mark.parametrize('direction,indices', [(1, [5, 0, 2, 2]), (-1, [0, 5, 3, 3])])
@pytest.mark.parametrize('moving_camera,moving_body', [(True, False), (False, True), (True, True)])
def test_translation(dtype, direction, indices, moving_camera, moving_body):
    camera, body = poses(dtype), poses(dtype)
    if moving_camera:
        camera[..., 1, :3] = [1, -.5, 2]
    if moving_body:
        body[..., 1, :3] = [2, 1, -1]
    result = rolling_shutter_view(camera, body, [[1, .5, -4]], [24, 18, 50, 30], [10, 13], 6, [5, 0, 2, 2],
                                  exposure_start=10.125, exposure=.25, line_delay=.5, direction=direction)
    time = 10.25 + np.array(indices).reshape(1, 1, 4) * .5
    fraction = (time[..., None, None] - 10) / 3
    depth = 4 + fraction * (moving_body + 2 * moving_camera)
    horizontal = 1 + fraction * (2 * moving_body - moving_camera)
    vertical = .5 + fraction * (moving_body + .5 * moving_camera)
    masks(result, np.ones(time.shape, bool), np.ones(depth.shape, bool))
    check(result.depth, depth, dtype)
    check(result.xy, np.stack([50 + 24 * horizontal / depth, 30 - 18 * vertical / depth], -1), dtype)
    check(result.time, time, dtype)


def test_short_arc_opposite_signs(dtype):
    camera, body = poses(dtype), poses(dtype)
    camera[..., 1, 3:] = [-1, 0, -1, 0]
    body[..., 1, 3:] = [-2, 0, 0, -2]
    result = rolling_shutter_view(camera, body, [[1, 0, -4]], [9, 12, 8, 30], [0, 2], 5, [1, 2, 3],
                                  exposure_start=0, line_delay=.5)
    angle = np.pi * np.array([1, 2, 3]).reshape(1, 1, 3, 1, 1) / 8
    sine, cosine = np.sin(angle), np.cos(angle)
    depth = 4 * cosine - sine * cosine
    horizontal = cosine**2 + 4 * sine
    masks(result, np.ones((1, 1, 3), bool), np.ones(depth.shape, bool))
    check(result.depth, depth, dtype)
    check(result.xy, np.stack([8 + 9 * horizontal / depth, 30 - 12 * sine / depth], -1), dtype)


@pytest.mark.parametrize('height,rows,delay', [(1, [0], .75), (7, [3, 6, 0], 0.)])
def test_global_or_single_line(dtype, height, rows, delay):
    camera, body = poses(dtype, count=2), poses(dtype)
    body[..., 1, 0] = 4
    body[..., 1, 3] = -1
    result = rolling_shutter_view(camera, body, [[1, 1, -2]], [8, 10, 2, 8], [2, 4], height, rows,
                                  exposure_start=[2, 3], exposure=[.5, 1], direction=[-1, 1], line_delay=delay)
    shape = (1, 2, len(rows), 1, 1)
    masks(result, np.ones(shape[:3], bool), np.ones(shape, bool))
    check(result.time, np.broadcast_to([[2.25], [3.5]], shape[:3]), dtype)
    check(result.xy, np.broadcast_to(np.array([[8, 3], [18, 3]])[:, None, None, None], (*shape, 2)), dtype)
    check(result.depth, np.full(shape, 2), dtype)


def test_missing_history_and_inclusive_endpoints(dtype):
    camera, body = poses(dtype, 3), poses(dtype, 3)
    body[..., 1, 0] = 2
    result = rolling_shutter_view(camera, body, [[0, 0, -1]], [1, 1, 3, 2], [[1, 3], [2, 2], [3, 1]],
                                  5, [0, 1, 2, 3, 4], exposure_start=-.25, exposure=.5, line_delay=1)
    covered = np.zeros((3, 1, 5), bool)
    covered[0, 0, 1:4] = True
    masks(result, covered, covered[..., None, None])
    np.testing.assert_array_equal(result.time, np.broadcast_to(np.arange(5, dtype=dtype), covered.shape), strict=True)
    np.testing.assert_array_equal(result.xy[result.valid], np.array([[3, 2], [4, 2], [5, 2]], dtype), strict=True)
    np.testing.assert_array_equal(result.depth[result.valid], np.ones(3, dtype), strict=True)


def test_batched_views(dtype):
    nenv = 129
    camera, body = poses(dtype, nenv, 2), poses(dtype, nenv, 2)
    env = np.arange(nenv)
    camera[..., 0] = env[:, None, None] / 128
    body[..., 2] = np.array([-2, -4])[:, None]
    body[..., 1, 0] = [1, -2]
    start = env / 8
    offset = (env % 7) / 16
    result = rolling_shutter_view(camera, body, [[0, 0, 0], [.5, 1, 0]], [[8, 4, 16, 9], [6, 8, 20, 10]],
                                  np.stack([start, start + 1], -1), 65, [64, 8, 0, 1, 7, 9, 31, 63], direction=[1, -1],
                                  exposure_start=(start + offset)[:, None], line_delay=[1 / 128, 1 / 64], exposure=.125)
    centers = np.array([[72, 16, 8, 9, 15, 17, 39, 71], [8, 120, 136, 134, 122, 118, 74, 10]]) / 128
    elapsed = offset[:, None, None] + centers
    covered = elapsed <= 1
    if dtype == np.float32:
        margin = 16 * np.finfo(dtype).eps
        threshold = (abs(elapsed) < margin * (start[:, None, None] + 1)) | (
            abs(elapsed - 1) < margin * (start[:, None, None] + 2))
        assert 100 * threshold.sum() <= elapsed.size
    shape = (*elapsed.shape, 2, 2)
    visible = np.broadcast_to(covered[..., None, None], shape)
    masks(result, covered, visible)
    check(result.time, start[:, None, None] + elapsed, dtype)
    depth = np.broadcast_to([[2], [4]], shape)
    horizontal = elapsed[..., None, None] * [[1], [-2]] + [0, .5] - env[:, None, None, None, None] / 128
    pixel = np.empty((*shape, 2))
    for view, (fx, fy, cx, cy) in enumerate([(8, 4, 16, 9), (6, 8, 20, 10)]):
        pixel[:, view, ..., 0] = cx + fx * horizontal[:, view] / depth[:, view]
        pixel[:, view, ..., 1] = cy - fy * np.array([0, 1]) / depth[:, view]
    check(result.depth, np.where(visible, depth, 0), dtype)
    check(result.xy, np.where(visible[..., None], pixel, 0), dtype)


def test_invalid_pose_is_local(dtype):
    camera, body = poses(dtype, count=2), poses(dtype, count=2)
    camera[0, 1, 0, 3] = 0
    body[0, 0, 1, 2] = np.nan
    result = rolling_shutter_view(camera, body, [[0, 0, -2], [np.nan, 1, -3]], [4, 4, 3, 2], [0, 1],
                                  480, np.array([0, 100], np.uint8), exposure_start=.25, line_delay=1 / 1024)
    visible = np.zeros((1, 2, 2, 2, 2), bool)
    visible[:, 0, :, 1, 0] = True
    masks(result, np.ones((1, 2, 2), bool), visible)
    check(result.xy[visible], [[3, 2], [3, 2]], dtype)
    check(result.depth[visible], [2, 2], dtype)


@pytest.mark.parametrize('invalid', [dict(rows=[-1]), dict(rows=[4]), dict(rows=[.5]), dict(direction=0),
                                     dict(line_delay=-1), dict(exposure=-1), dict(exposure_start=np.nan)])
def test_invalid_schedule(invalid):
    pair = poses(np.float32)
    settings = dict(rows=[0], exposure_start=0, line_delay=1) | invalid
    with pytest.raises(ValueError):
        rolling_shutter_view(pair, pair, [[0, 0, -1]], [1, 1, 0, 0], [0, 1], 4, **settings)


LIMIT = 16 * np.finfo(np.float32).eps


def _inputs(case):
    env = 129 if case == 'tail' else (1 if case == 'single' else 7)
    cameras = 2 if case in ('mixed', 'invalid', 'reuse') else 1
    bodies = 2 if case in ('mixed', 'invalid') else 1
    camera = np.zeros((env, cameras, 2, 7), np.float32)
    body = np.zeros((env, bodies, 2, 7), np.float32)
    camera[..., 3] = body[..., 3] = 1
    camera[..., 1, :3] = [.25, -.5, .25]
    camera[:, :, :, 0] = np.arange(env, dtype=np.float32)[:, None, None] / 128 + camera[..., 0]
    body[..., 2] = -5
    body[..., 1, :3] = [1, .5, -6]
    body[:, -1, :, 0] += .25
    points = np.broadcast_to(np.array([[.5, 1, 0], [-1, .25, .5], [0, 0, 7]], np.float32),
                             (env, bodies, 3, 3)).copy()
    lens = [[72, 64, 120, 80], [90, 94, 99, 110]][:cameras]
    frames = np.broadcast_to(np.array([10, 13], np.float32), (env, 2)).copy()
    height, rows = 9, [8, 0, 5, 5]
    options = dict(exposure_start=10.125, line_delay=.25, exposure=.25)
    if case == 'single':
        height, rows = 1, [0]
    if case in ('rotation', 'mixed', 'tail'):
        camera[..., 1, 3:] = [-2, 0, 0, -1]
        body[..., 1, 3:] = [-1, 0, 0, 1]
    if case == 'mixed':
        options.update(direction=[-1, 1], exposure_start=[10.5, 11], line_delay=[.125, 0],
                       exposure=[.125, .5], near=[5.25, .1])
        camera[:, 1, :, 1] += .5
    if case == 'global':
        options.update(direction=-1, line_delay=0., exposure=.75)
    if case == 'invalid':
        camera[0, 0, 0, 3] = np.nan
        camera[1, 1, 1, 3:] = 0
        body[2, 0, 1, 0] = np.inf
        body[3, 1, 0, 3:] = 0
        points[4, 1, 1, 0] = np.nan
    if case == 'tail':
        options.update(direction=np.where(np.arange(env)[:, None] % 2, -1, 1),
                       exposure_start=10.125 + np.arange(env)[:, None] / 256)
        frames[0] = [10.25, 12.25]
        frames[1] = [11, 11]
        frames[2] = [13, 10]
        frames[3] = [10.75, 12]
        frames[-1] = [11, 12.5]
    return (camera, body, points, lens, frames, height, rows), options


def _compiled(kernel, data, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compile_trn2 = compiled_support.namespace()['compile_trn2']
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            _, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
        stats = resources(artifacts)
        assert '--target trn2' in (artifacts / 'log-neuron-cc.txt').read_text()
        assert stats['neff_bytes'] > 0 and 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        counts = stats['instructions']
        assert counts['Vector'] > 0 and counts['Scalar'] > 0 and counts['DMA'] == kernel.instructions['DMA']
        for mask in (outputs[1], outputs[4], outputs[5]):
            assert mask.dtype == np.int32 and np.isin(mask, [0, 1]).all()
        batches.append(outputs)
    result = {}
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        host = getattr(data, name)
        raw = np.concatenate(parts).reshape(-1, *host.shape[1:])[:data.nenv]
        result[name] = raw.astype(host.dtype, copy=False)
    return data.replace(**result)


def _check(result, args, options):
    from neuron_sim.sensors.models.rolling_shutter_view import kernel as shutter

    actual = shutter.RollingShutterView(*(getattr(result, name) for name in shutter.BINDING.writes[:-1]))
    expected = reference(*args, **options)
    bad = ~np.isfinite(args[2]).all(axis=(1, 2, 3))
    for poses in args[:2]:
        bad |= ~np.isfinite(poses).all(axis=(1, 2, 3)) | (poses[..., 3:] == 0).all(-1).any(axis=(1, 2))
    np.testing.assert_array_equal(result.bad, bad, strict=True)
    frames = np.broadcast_to(np.asarray(args[4], np.float32), (len(args[0]), 2))
    start, stop = frames.T[:, :, None, None]
    boundary = (abs(expected.time - start) < LIMIT * (abs(start) + 1)) | (
        abs(expected.time - stop) < LIMIT * (abs(stop) + 1))
    assert boundary.sum() * 100 <= boundary.size
    np.testing.assert_array_equal(actual.time[boundary], expected.time[boundary])
    fraction = np.divide(expected.time - start, stop - start, where=expected.time_valid,
                         out=np.zeros_like(expected.time))
    depth = 5 + 1.25 * fraction[..., None, None] - args[2][:, None, None, :, :, 2]
    near = np.asarray(options.get('near', 0.), np.float32)[..., None, None, None]
    close = expected.time_valid[..., None, None] & (abs(depth - near) < LIMIT * (abs(near) + 1))
    assert close.sum() * 100 <= close.size
    for name in expected._fields:
        value, target = getattr(actual, name), getattr(expected, name)
        if target.dtype == bool:
            np.testing.assert_array_equal(value, target, strict=True)
        else:
            assert value.shape == target.shape and value.dtype == target.dtype == np.float32
            ratio = abs(value.astype(float) - target) / (LIMIT * (abs(target.astype(float)) + 1))
            assert ratio.max() <= 1
    assert not actual.xy[~actual.valid].view(np.uint32).any()
    assert not actual.depth[~actual.valid].view(np.uint32).any()


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['single', 'global', 'mixed', 'rotation', 'invalid', 'tail', 'reuse'])
def test_shutter(case, level, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.models.rolling_shutter_view import kernel as shutter
    from tests.support import kernel_contract_checks as _testing

    args, options = _inputs(case)
    scene, data = shutter.bind(*args, **options)
    kernel = shutter.build(scene) if level == 'trn2' else None
    launches = [(args, options, data)]
    if case == 'reuse':
        changed = dict(exposure_start=[9.5, 11], line_delay=[.5, 0], exposure=[.25, .125], direction=[-1, 1])
        other = (*args[:4], [10, 12.75], args[5], [1, 7, 0, 4])
        same, rebound = shutter.bind(*other, **changed)
        assert same == scene
        launches.append((other, changed, rebound))
    for index, (inputs, controls, packed) in enumerate(launches):
        if level == 'nki':
            with _testing.simulator_only():
                result, info = _conv.run_segment(scene, packed, shutter.BINDING.segment)
            assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('rolling_shutter_view', 'kernel')
            assert info['instructions']['DMA'] == 11 * ((packed.nenv + 127) // 128)
            assert len(scene._kernels) == 1
            if index == 0:
                kernel = next(iter(scene._kernels.values()))
            assert next(iter(scene._kernels.values())) is kernel
        else:
            result = _compiled(kernel, packed, tmp_path / str(index))
        assert kernel.sbuf_peak <= _conv.CAPACITY and kernel.instructions['DMA'] == 11
        _check(result, inputs, controls)


@pytest.mark.simulator
@pytest.mark.parametrize('cameras,bodies,points', [(2, 0, 2), (2, 2, 0), (2, 0, 0), (0, 2, 2)])
def test_empty_selection(cameras, bodies, points):
    """No bodies, no points or no cameras give empty outputs, with row times and coverage as on the reference."""
    from neuron_sim.sensors.models.rolling_shutter_view import kernel as shutter
    from tests.support import kernel_contract_checks as _testing

    args = (poses(np.float32, 3, cameras), poses(np.float32, 3, bodies), np.zeros((points, 3), np.float32),
            [64, 32, 80, 60], [10, 12], 6, [5, 0, 2])
    options = dict(exposure_start=10.5, line_delay=.25, exposure=.125, direction=-1)
    expected = reference(*args, **options)
    # Without cameras every output has zero elements: nothing to launch, and the reference must not run.
    with _testing.simulator_only(launch=bool(cameras)):
        result = shutter.run(*args, **options)
    for name in expected._fields:
        value, target = getattr(result, name), getattr(expected, name)
        assert value.shape == target.shape and value.dtype == target.dtype, name
        if target.dtype == bool:
            np.testing.assert_array_equal(value, target, strict=True)
        elif target.size:
            ratio = abs(value.astype(float) - target) / (LIMIT * (abs(target.astype(float)) + 1))
            assert ratio.max() <= 1, (name, ratio.max())
