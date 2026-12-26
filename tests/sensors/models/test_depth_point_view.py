"""Analytic planes, forward projection and stable depth selection."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.sensors.models.depth_point_view.reference import depth_point_view
from neuron_sim.sensors.models.depth_point_view.reference import depth_point_view as reference
from tests.support import compiled as compiled_support

CASES = ('axial', 'ray', 'transport', 'tail', 'missing', 'calibration', 'limits', 'zero', 'single')


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _poses(dtype, nenv=1, ncam=1):
    position = np.zeros((nenv, ncam, 3), dtype)
    rotation = np.broadcast_to(np.eye(3, dtype=dtype), (nenv, ncam, 3, 3)).copy()
    return position, rotation


def _reference_check(actual, expected, dtype):
    assert actual.dtype == dtype
    _error(actual, expected, dtype)


def _error(actual, expected, dtype):
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    error = abs(actual.astype(np.float64) - expected) / (1 + abs(expected))
    ratio = error.max() / (16 * np.finfo(dtype).eps)
    assert ratio <= 1


def _layout(view, sources, overflow, invalid):
    sources = np.asarray(sources, np.int32)
    np.testing.assert_array_equal(view.source_pixel, sources, strict=True)
    np.testing.assert_array_equal(view.count, (sources >= 0).sum(-1, dtype=np.int32), strict=True)
    np.testing.assert_array_equal(view.overflow, np.broadcast_to(overflow, sources.shape[:2]), strict=True)
    np.testing.assert_array_equal(view.invalid, np.broadcast_to(invalid, sources.shape[:2]), strict=True)
    assert view.points.shape == (*sources.shape, 3)
    assert np.isfinite(view.points).all()
    np.testing.assert_array_equal(view.points[sources < 0], 0)


@pytest.mark.parametrize('ray_distance', [False, True])
def test_plane(dtype, ray_distance):
    plane = np.array([[-2, 1, -4], [0, 1, -4], [2, 1, -4],
                      [-2, 0, -4], [0, 0, -4], [2, 0, -4]], np.float64)
    samples = np.linalg.norm(plane, axis=-1) if ray_distance else -plane[:, 2]
    depth = samples.astype(dtype).reshape(1, 1, 2, 3)
    view = depth_point_view(depth, *_poses(dtype), [2, 4, 1.5, 1.5], 8, ray_distance=ray_distance)
    _layout(view, [[[0, 1, 2, 3, 4, 5, -1, -1]]], False, False)
    _reference_check(view.points[0, 0, :6], plane, dtype)


def test_off_axis_distance(dtype):
    depth = np.full((1, 2, 1, 1), 5, dtype)
    view = depth_point_view(depth, *_poses(dtype, 1, 2), [4, 2, 3.5, 0.5], 1,
                            ray_distance=[False, True], depth_min=4.5, depth_max=5.5)
    _layout(view, [[[0], [0]]], False, False)
    _reference_check(view.points[0, :, 0], [[-3.75, 0, -5], [-3, 0, -4]], dtype)


def test_reference_frame(dtype):
    position = np.array([[[7, 3, 4]]], dtype)
    rotation = np.array([[[[0, 0, 1], [0, 1, 0], [-1, 0, 0]]]], dtype)
    basis = np.array([[[0, -1, 0], [1, 0, 0], [0, 0, 1]]], dtype)
    view = depth_point_view(np.full((1, 1, 1, 2), 2, dtype), position, rotation, [2, 2, .5, 1.5], 2,
                            ref_xpos=[[2, 1, -1]], ref_xmat=basis)
    _layout(view, [[[0, 1]]], False, False)
    _reference_check(view.points[0, 0], [[3, -3, 5], [3, -3, 4]], dtype)


@pytest.mark.parametrize('ray_distance', [False, True])
def test_perspective_roundtrip(dtype, ray_distance):
    rng = np.random.default_rng(79)
    position = rng.uniform(-.25, .25, (7, 2, 3)).astype(dtype)
    rotation = np.linalg.qr(rng.normal(size=(7, 2, 3, 3)))[0].astype(dtype)
    origin = rng.uniform(-.25, .25, (7, 3)).astype(dtype)
    basis = np.linalg.qr(rng.normal(size=(7, 3, 3)))[0].astype(dtype)
    lens = np.array([[3.5, 2.75, 1.75, 1.25], [2.25, 4.5, 2.5, .75]])
    depth = rng.uniform(1, 3, (7, 2, 3, 5)).astype(dtype)
    view = depth_point_view(depth, position, rotation, lens, 15, ray_distance=ray_distance,
                            ref_xpos=origin, ref_xmat=basis)
    _layout(view, np.broadcast_to(np.arange(15), (7, 2, 15)), False, False)
    assert view.points.dtype == dtype
    world = view.points.astype(np.float64) @ basis[:, None].swapaxes(-1, -2) + origin[:, None, None]
    local = (world - position[:, :, None]) @ rotation
    axial = -local[..., 2]
    assert (axial > 0).all()
    projected = local[..., :2] / axial[..., None] * (lens[:, None, :2] * [1, -1]) + lens[:, None, 2:]
    pixels = np.stack(np.indices((3, 5))[::-1], -1).reshape(15, 2) + .5
    _error(projected, np.broadcast_to(pixels, projected.shape), dtype)
    recovered = np.linalg.norm(local, axis=-1) if ray_distance else axial
    _error(recovered, depth.reshape(7, 2, 15), dtype)
    expected = np.empty_like(view.points, dtype=np.float64)
    for env, camera in np.ndindex(7, 2):
        fx, fy, cx, cy = lens[camera]
        projection = np.array([[fx, 0, -cx], [0, -fy, -cy], [0, 0, -1]])
        rays = np.linalg.solve(projection, np.column_stack((pixels, np.ones(15))).T)
        if ray_distance:
            rays /= np.linalg.norm(rays, axis=0)
        coordinates = rays * depth[env, camera].ravel()
        global_points = rotation[env, camera] @ coordinates + position[env, camera, :, None]
        expected[env, camera] = np.linalg.solve(basis[env], global_points - origin[env, :, None]).T
    _reference_check(view.points, expected, dtype)


def test_missing_and_dynamic_selection(dtype):
    depth = np.array([[[[-1, 0, np.nan, np.inf], [-np.inf, 2, 3, 4]]]], dtype)
    selected = np.ones_like(depth, bool)
    with np.errstate(all='raise'):
        for include_missing in (True, False):
            selected.flat[:5] = include_missing
            view = depth_point_view(depth, *_poses(dtype), [1, 1, .5, .5], 4, selected=selected,
                                    depth_min=1.5, depth_max=3.5)
            _layout(view, [[[5, 6, -1, -1]]], False, include_missing)
            _reference_check(view.points[0, 0, :2], [[2, -2, -2], [6, -3, -3]], dtype)


@pytest.mark.parametrize('capacity', [0, 2, 3, 6])
def test_stable_capacity(dtype, capacity):
    depth = np.array([[[[3, 9, 1], [2, 4, 5]]]], dtype)
    view = depth_point_view(depth, *_poses(dtype), [1, 1, .5, .5], capacity,
                            selected=[[True, True, False], [True, True, True]], depth_min=1.5, depth_max=4.5)
    _layout(view, [[[0, 3, 4, -1, -1, -1][:capacity]]], capacity < 3, False)
    if capacity:
        _reference_check(view.points[0, 0, :3], [[0, 0, -3], [0, -2, -2], [4, -4, -4]][:capacity], dtype)


def test_inclusive_endpoints():
    depth = np.array([[[[1., 2., 3., 4.]]]])
    view = depth_point_view(depth, *_poses(np.float64), [1, 1, .5, .5], 2, depth_min=2, depth_max=3)
    _layout(view, [[[1, 2]]], False, False)


def test_129_environments(dtype):
    position, rotation = _poses(dtype, 129, 2)
    position[..., 0] = np.arange(129)[:, None]
    position[:, 1, 1] = 7
    depth = np.broadcast_to(np.arange(1, 7, dtype=dtype), (129, 2, 1, 6))
    frames = np.arange(258).reshape(129, 2)
    selected = (frames[..., None, None] + np.arange(6)) % 3 != 0
    upper = frames % 7 + .25
    view = depth_point_view(depth, position, rotation, [2, 1, .5, .5], 2, selected=selected, depth_max=upper)
    source = np.full((129, 2, 2), -1, np.int32)
    overflow = np.zeros((129, 2), bool)
    expected = np.zeros((129, 2, 2, 3))
    for env, camera in np.ndindex(129, 2):
        frame = 2 * env + camera
        indices = [col for col in range(frame % 7) if (frame + col) % 3]
        overflow[env, camera] = len(indices) > 2
        for slot, col in enumerate(indices[:2]):
            source[env, camera, slot] = col
            expected[env, camera, slot] = [env + col * (col + 1) / 2, 7 * camera, -col - 1]
    _layout(view, source, overflow, False)
    _reference_check(view.points, expected, dtype)


def test_invalid_frame_isolation(dtype):
    position, rotation = _poses(dtype, 3, 2)
    rotation[0, 0, 1, 1] = -1
    position[0, 1, 2] = np.nan
    lens = np.ones((3, 2, 4), dtype)
    lens[1, 0, 0] = 0
    basis = np.broadcast_to(np.eye(3, dtype=dtype), (3, 3, 3)).copy()
    basis[2, 1, 1] = 2
    view = depth_point_view(np.ones((3, 2, 1, 1), dtype), position, rotation, lens, 1, ref_xmat=basis)
    _layout(view, [[[-1], [-1]], [[-1], [0]], [[-1], [-1]]], False, [[True, True], [True, False], [True, True]])


def test_nonfinite_result_and_bad_limits(dtype):
    depth = np.array([[[[np.finfo(dtype).max, 1]], [[1, 2]], [[1, 2]]]], dtype)
    with np.errstate(all='raise'):
        view = depth_point_view(depth, *_poses(dtype, 1, 3), [1, 1, 2.5, .5], 1,
                                depth_min=[0, 3, 0], depth_max=[np.inf, 2, np.nan])
    _layout(view, [[[1], [-1], [-1]]], False, True)
    _reference_check(view.points[0, 0, 0], [-1, 0, -1], dtype)


@pytest.mark.parametrize('capacity', [-1, 1.5, True])
def test_bad_capacity(capacity):
    with pytest.raises(ValueError, match='capacity'):
        depth_point_view(np.ones((1, 1, 1, 1)), *_poses(np.float64), [1, 1, 0, 0], capacity)


def _inputs(case):
    env = 129 if case == 'tail' else (1 if case in ('axial', 'ray', 'single') else 7)
    cameras = 1 if env == 1 else 2
    height, width = (1, 1) if case == 'single' else (2, 4)
    frames = (env, cameras)
    frame = np.arange(env * cameras).reshape(frames)
    depth = np.arange(1, height * width + 1, dtype=np.float32).reshape(height, width)
    depth = depth + (frame[..., None, None] % 11).astype(np.float32) / 16
    position = np.zeros((*frames, 3), np.float32)
    rotation = np.broadcast_to(np.eye(3, dtype=np.float32), (*frames, 3, 3)).copy()
    lens = np.broadcast_to(np.array([2.75, 1.25, .75, 1.2], np.float32), (*frames, 4)).copy()
    options = {}
    capacity = height * width
    if case == 'ray':
        options.update(ray_distance=True, depth_min=2., depth_max=6.)
    if case in ('transport', 'tail'):
        position[..., 0] = frame / 16
        position[..., 1] = -.25
        rotation[:, 1] = [[.6, -.8, 0], [.8, .6, 0], [0, 0, 1]]
        lens[..., 0] += frame % 5
        basis = np.roll(rotation[:, 0], 1, axis=-1)
        basis[1::2] = [[1, 0, 0], [0, .8, -.6], [0, .6, .8]]
        selected = (frame[..., None, None] + np.arange(8).reshape(2, 4)) % 3 != 0
        options.update(ref_xpos=position[:, 0] / 3, ref_xmat=basis, selected=selected,
                       ray_distance=frame % 3 == 1, depth_min=.75, depth_max=frame % 9 + .8)
        capacity = 3
    if case in ('missing', 'zero'):
        depth[:, 0, 0] = [-1, 0, np.nan, np.inf]
        depth[:, 1, 1] = [-np.inf, np.nan, 0, -1]
        selected = np.ones_like(depth, bool)
        selected[::2, 1, 1] = False
        selected[1, 0] = False
        selected[-1, 0, 0] = False
        depth[-1, 0, 1, -1] = np.nan
        options.update(selected=selected, depth_min=2.5, depth_max=7.5)
        capacity = 0 if case == 'zero' else 2
    if case == 'calibration':
        rotation[0, 0, 0, 0] = -1
        rotation[1, 1, 1, 2] = .01
        position[2, 1, 0] = np.nan
        lens[3, 0, 0] = 0
        lens[3, 1, 1] = -1
        lens[4, 0, 3] = np.inf
        basis = np.broadcast_to(np.eye(3, dtype=np.float32), (env, 3, 3)).copy()
        basis[5, 2, 2] = 2
        origin = np.zeros((env, 3), np.float32)
        origin[6, 0] = np.inf
        options.update(ref_xpos=origin, ref_xmat=basis)
        capacity = 10
    if case == 'limits':
        lower = np.zeros(frames, np.float32)
        upper = np.full(frames, np.inf, np.float32)
        lower[:4, 1] = [np.inf, np.nan, -1, 4]
        upper[3:6, 1] = [3, np.nan, -np.inf]
        depth[0, 0, 0, 0] = np.finfo(np.float32).max
        lens[0, 0] = [1, 1, 2.5, .5]
        options.update(depth_min=lower, depth_max=upper)
    return (depth, position, rotation, lens, capacity), options


def _compiled(kernel, data, tmp_path):
    from neuronxcc.proto import ir_debug_info_pb2

    from neuron_sim.sensors.models.depth_point_view import kernel as view

    compiler = compiled_support.fresh()
    chunks = {name: [] for name in kernel.output_names}
    for index, args in enumerate(kernel.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        path, raw = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        counts = compiler.instruction_counts(folder)
        assert Path(path).stat().st_size and counts['TENSOR_TENSOR'] and counts['ACTIVATE']
        queues = {}
        for artifact in (folder / 'sg00').glob('debug_info_asm_*.dbg'):
            info = ir_debug_info_pb2.ir_debug_info.FromString(artifact.read_bytes())
            queues[artifact.stem.removeprefix('debug_info_asm_')] = len(info.instructions)
        assert queues['Activation'] and queues['DVE'] and queues['Pool']
        assert counts['UNKNOWN(0xd4)'] == kernel.instructions['DMA']
        for name, value in zip(kernel.output_names, raw, strict=True):
            host = getattr(data, name)
            assert value.dtype == (np.float32 if name == 'points' else np.int32)
            if host.dtype == bool:
                assert ((value == 0) | (value == 1)).all()
            chunks[name].append(value.reshape(128 * kernel.G, *host.shape[1:]).astype(host.dtype))
    result = data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})
    return view.DepthPointView(*(getattr(result, name) for name in kernel.writes))


def _kernel_check(actual, expected):
    for name in expected._fields[1:]:
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True)
    assert actual.points.shape == expected.points.shape and actual.points.dtype == expected.points.dtype == np.float32
    target = expected.points.astype(np.float64)
    error = abs(actual.points - target)
    ratio = error / (16 * np.finfo(np.float32).eps * (abs(target) + 1))
    assert ratio.max(initial=0) <= 1
    assert not actual.points[expected.source_pixel == -1].any()


@pytest.mark.parametrize('level', (pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)))
@pytest.mark.parametrize('case', CASES)
def test_view(level, case, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.models.depth_point_view import kernel as view
    from tests.support import kernel_contract_checks as _testing

    inputs, options = _inputs(case)
    expected = reference(*inputs, **options)
    scene, data = view.bind(*inputs, **options)
    kernel = view.build(scene)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    if level == 'nki':
        with _testing.simulator_only(), patch.object(kernel, 'simulate_batch', wraps=kernel.simulate_batch) as launch:
            result, info = _conv.run_segment(scene, data, 'depth_point_view')
        assert launch.call_count == (data.nenv + 127) // 128
        assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('depth_point_view', 'kernel')
        assert info['instructions']['DMA'] == (12 if scene.capacity else 10) * launch.call_count
        actual = view.DepthPointView(*(getattr(result, name) for name in kernel.writes))
    else:
        actual = _compiled(kernel, data, tmp_path)
    _kernel_check(actual, expected)


@pytest.mark.simulator
def test_nki_dynamic_reuse():
    from neuron_sim.sensors.models.depth_point_view import kernel as view
    from tests.support import kernel_contract_checks as _testing

    inputs, options = _inputs('tail')
    scene, data = view.bind(*inputs, **options)
    kernel = view.build(scene)
    for step in range(2):
        depth = inputs[0] + np.float32(step / 2)
        dynamic = dict(options, ray_distance=options['ray_distance'] ^ bool(step),
                       selected=options['selected'] ^ bool(step))
        updated = data.replace(depth=depth, selected=dynamic['selected'], ray_distance=dynamic['ray_distance'])
        with _testing.simulator_only():
            result = kernel.simulate(updated)
        actual = view.DepthPointView(*(getattr(result, name) for name in kernel.writes))
        _kernel_check(actual, reference(depth, *inputs[1:], **dynamic))
