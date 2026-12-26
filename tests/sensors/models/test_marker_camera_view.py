"""Homogeneous and closed-form references for marker observations.

Compare real NKI launches and compiled trn2 programs with the reference.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sensors.models.marker_camera_view.reference import run
from neuron_sim.sensors.models.marker_camera_view.reference import run as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

LIMIT = 16 * np.finfo(np.float32).eps
CASES = ('single', 'dynamic', 'switch', 'invalid', 'nonfinite', 'clip', 'behind', 'tail', 'empty_tables')


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, nenv=1, bodies=2, cameras=2):
    def rotations(count):
        return np.broadcast_to(np.eye(3, dtype=dtype), (nenv, count, 3, 3)).copy()

    return dict(xpos=np.zeros((nenv, bodies, 3), dtype), xmat=rotations(bodies),
                cam_xpos=np.zeros((nenv, cameras, 3), dtype), cam_xmat=rotations(cameras),
                bodyid=0, camid=0, local_points=[[0, 0, -2]], intrinsics=[4, 4, 4, 3], width=8, height=6)


def check(actual, expected, dtype):
    expected = np.asarray(expected, np.float64)
    assert actual.dtype == dtype and actual.shape == expected.shape
    limit = LIMIT if dtype == np.float32 else 64 * np.finfo(np.float64).eps
    ratio = abs(actual.astype(np.float64) - expected) / (limit * (abs(expected) + 1))
    assert np.all(ratio <= 1), ratio.max()


def check_bits(actual, expected, dtype, *comparisons):
    if dtype == np.float32:
        close = np.zeros(actual.shape, bool)
        for value, threshold in comparisons:
            close |= abs(np.asarray(value, float) - threshold) < LIMIT * (abs(threshold) + 1)
        assert 100 * close.sum() <= close.size
    np.testing.assert_array_equal(actual, np.asarray(expected, bool), strict=True)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_homogeneous_dynamic_indices(dtype, nenv):
    args = scene(dtype, nenv)
    rng = np.random.default_rng(78)
    for field in ('xmat', 'cam_xmat'):
        angle = rng.uniform(-.4, .4, (nenv, 2))
        cosine, sine = np.cos(angle), np.sin(angle)
        matrix = args[field]
        first, second = (0, 1) if field == 'xmat' else (1, 2)
        matrix[..., first, first] = matrix[..., second, second] = cosine
        matrix[..., first, second] = -sine
        matrix[..., second, first] = sine
    args['xpos'][:] = rng.uniform(-.3, .3, (nenv, 2, 3)) + [0, 0, -5]
    args['cam_xpos'][:] = rng.uniform(-.4, .4, (nenv, 2, 3))
    env, marker = np.indices((nenv, 6))
    args.update(bodyid=(env + marker // 2) % 2, camid=(env + marker) % 2,
                local_points=rng.uniform(-.5, .5, (nenv, 6, 3)).astype(dtype),
                intrinsics=np.array([[3.1, 2.6, 3.7, 3.5], [4.2, 3.3, 4.5, 2.7]], dtype))
    for value in args.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    output = run(**args)
    world = np.empty((*env.shape, 3))
    camera = np.empty_like(world)
    image = np.empty_like(world)
    for row, slot in np.ndindex(env.shape):
        body = args['bodyid'][row, slot]
        cam = args['camid'][row, slot]
        model = np.eye(4)
        model[:3, :3] = args['xmat'][row, body]
        model[:3, 3] = args['xpos'][row, body]
        view = np.eye(4)
        view[:3, :3] = args['cam_xmat'][row, cam].T
        view[:3, 3] = -view[:3, :3] @ args['cam_xpos'][row, cam]
        fx, fy, cx, cy = args['intrinsics'][cam].astype(float)
        projection = np.array([[fx, 0, -cx, 0], [0, -fy, -cy, 0], [0, 0, -1, 0]])
        point = np.array([*args['local_points'][row, slot], 1.], float)
        world[row, slot] = (model @ point)[:3]
        camera[row, slot] = (view @ model @ point)[:3]
        image[row, slot] = projection @ view @ model @ point
    depth = image[..., 2]
    xy = image[..., :2] / depth[..., None]
    check(output.world, world, dtype)
    check(output.camera, camera, dtype)
    check(output.depth, depth, dtype)
    check(output.xy, xy, dtype)
    horizontal, vertical = xy.transpose(2, 0, 1)
    valid = (horizontal >= 0) & (horizontal < 8) & (vertical >= 0) & (vertical < 6) & (depth > 0)
    check_bits(output.valid, valid, dtype, (horizontal, 0), (horizontal, 8), (vertical, 0), (vertical, 6), (depth, 0))
    assert not output.occluded.any()


def test_frustum_edges_and_signed_depth(dtype):
    args = scene(dtype)
    horizontal, vertical = np.meshgrid(np.arange(-8, 24) / 2 + .25, np.arange(-8, 24) / 2 + .25)
    points = np.column_stack((horizontal.ravel() - 4, 3 - vertical.ravel(), np.full(horizontal.size, -4)))
    edges = [[-4, 0, -4], [4, 0, -4], [0, 3, -4], [0, -3, -4], [0, 0, 0], [1, 2, 3],
             [0, 0, -1], [0, 0, -5], [0, 0, -6], [0, 0, -.5]]
    args.update(local_points=np.vstack((points, edges)), near=1, far=5)
    output = run(**args)
    depth = -args['local_points'][None, :, 2]
    check(output.depth, depth, dtype)
    expected = (horizontal >= 0) & (horizontal < 8) & (vertical >= 0) & (vertical < 6)
    bits = np.r_[expected.ravel(), [1, 0, 1, 0, 0, 0, 0, 1, 0, 0]][None]
    pixels = np.vstack((np.column_stack((horizontal.ravel(), vertical.ravel())),
                        [[0, 3], [8, 3], [4, 0], [4, 6], [0, 0], [0, 0], [4, 3], [4, 3], [4, 3], [4, 3]]))
    check(output.xy, pixels[None], dtype)
    check_bits(output.valid, bits, dtype, (depth, 0), (depth, 1), (depth, 5),
               (pixels[:, 0], 0), (pixels[:, 0], 8), (pixels[:, 1], 0), (pixels[:, 1], 6))


def test_occlusion_camera_switch(dtype):
    args = scene(dtype, 129)
    buffer = np.full((129, 2, 6, 8), -1, dtype)
    buffer[:, 0, 1, 5] = 3
    buffer[:, 1, 1, 5] = 4.25
    buffer[:4, 0, 1, 5] = [4, np.nan, np.inf, 0]
    args.update(local_points=[[1.75, 1.5, -4], [1.75, 1.5, -4], [-8, 1, -4]],
                camid=(np.arange(129)[:, None] + [0, 1, 0]) % 2, raster_depth=buffer)
    output = run(**args)
    expected = args['camid'] == 0
    expected[:4] = False
    expected[:, 2] = False
    samples = buffer[np.arange(129)[:, None], args['camid'][:, :2], 1, 5]
    check_bits(output.occluded[:, :2], expected[:, :2], dtype, (samples, 4), (samples, 0))
    assert not output.occluded[:, 2].any()
    check_bits(output.valid, np.tile([True, True, False], (129, 1)), dtype)
    args['camid'] = 1 - args['camid']
    switched = run(**args)
    np.testing.assert_array_equal(switched.occluded[:, :2], expected[:, 1::-1])


def test_per_camera_clipping_and_bad_pose(dtype):
    args = scene(dtype, 2)
    args.update(local_points=[[0, 0, -2], [0, 0, -2], [0, 0, -4], [0, 0, -4]],
                camid=[0, 1, 0, 1], near=[1, 3], far=[3, 5])
    args['cam_xmat'][1, 1, 0, 0] = np.nan
    output = run(**args)
    check_bits(output.valid, [[1, 0, 0, 1], [1, 0, 0, 0]], dtype)
    check(output.depth, [[2, 2, 4, 4], [2, 0, 4, 0]], dtype)
    for field in output:
        assert not field[1, 1::2].any()


def test_invalid_indices_and_nonfinite_points(dtype):
    args = scene(dtype)
    args.update(bodyid=[-1, 0, 2, 1, 0, 1], camid=[1, -1, 0, 2, 1, 0],
                local_points=[[1, 1, -2]] * 4 + [[np.nan, 0, -2], [1, 1, -2]])
    output = run(**args)
    for field in output:
        assert not field[:, :5].any()
    assert output.valid[0, 5]
    check(output.xy[:, 5], [[6, 1]], dtype)


@pytest.mark.parametrize('nenv,bodies,cameras,count', [(0, 2, 2, 3), (7, 2, 2, 0), (1, 0, 2, 3), (1, 2, 0, 3)])
def test_empty_axes(dtype, nenv, bodies, cameras, count):
    args = scene(dtype, nenv, bodies, cameras)
    args.update(local_points=np.zeros((count, 3), dtype), bodyid=[0] * count, camid=[0] * count,
                raster_depth=np.zeros((nenv, cameras, 6, 8), dtype))
    output = run(**args)
    for field, tail in zip(output, [(3,), (3,), (2,), (), (), ()], strict=True):
        assert field.shape == (nenv, count, *tail) and not field.any()


@pytest.mark.parametrize('change', [dict(camid=0.5), dict(bodyid=True), dict(near=2, far=2),
                                    dict(intrinsics=[4, 0, 4, 3]), dict(raster_depth=np.ones((1, 2, 8, 6)))])
def test_invalid_inputs(change):
    with pytest.raises((TypeError, ValueError)):
        run(**(scene(np.float64) | change))


def _scene(case):
    env = 1 if case == 'single' else (129 if case in ('clip', 'tail') else 7)
    rows = np.arange(env)[:, None]
    pos = np.zeros((env, 2, 3), np.float32)
    cam = np.zeros_like(pos)
    rotation = np.broadcast_to(np.eye(3, dtype=np.float32), (env, 2, 3, 3)).copy()
    view = rotation.copy()
    points = np.array([[1.75, 1.5, -4], [-.5, -.2, -3.25], [1.25, -.7, -2.75], [-.5, .25, -5.5]], 'f')
    args = dict(xpos=pos, xmat=rotation, cam_xpos=cam, cam_xmat=view, bodyid=0, camid=0,
                local_points=points, intrinsics=[4, 4, 4, 3], width=8, height=6)
    if case == 'single':
        return args
    args.update(bodyid=(rows + [1, 0, 0, 1]) % 2, camid=(rows + [0, 0, 1, 1]) % 2)
    if case in ('dynamic', 'invalid', 'nonfinite', 'tail'):
        rotation[:, 1] = [[.8, -.6, 0], [.6, .8, 0], [0, 0, 1]]
        view[:, 1] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        pos[:, 1] = [.25, -.125, -.375]
        cam[:, 1] = [-.125, .25, .125]
        cam[..., 0] += rows / 1024
        local = np.broadcast_to(points, (env, 4, 3)).copy()
        local[..., 1] += rows / 512
        args.update(local_points=local, intrinsics=[[3.1, 2.6, 3.7, 3.5], [4.2, 3.3, 4.5, 2.7]],
                    near=[.1, .25], far=[6., 5.])
    if case == 'dynamic':
        view[:, 0] = [[1, 0, 0], [0, .96, -.28], [0, .28, .96]]
    if case == 'invalid':
        args['bodyid'][::2, :2] = [-1, 2**40]
        args['camid'][1::2, 1:3] = [2, -3]
    if case == 'nonfinite':
        pos[0, 1, 1] = np.nan
        view[2, 0, 1, 0] = np.inf
        args['local_points'][3, 2, 0] = -np.inf
    if case == 'behind':
        points[:] = [[1, 2, 1], [1.5, -2, 3], [3e30, 1, -1], [-1, 2, -4]]
    if case == 'clip':
        points[:] = [[-5, 0, -4], [0, -4.5, -4], [.1, .2, -.5], [1, 1, -7]]
        local = np.broadcast_to(points, (env, 4, 3)).copy()
        local[0] = [[-4, 0, -4], [4, 0, -4], [0, 0, -1], [0, 0, -5]]
        local[1, 0] = [1, 1, 0]
        args.update(local_points=local, near=1., far=5.)
    if case == 'empty_tables':
        args.update(xpos=pos[:, :0], xmat=rotation[:, :0], cam_xpos=cam[:, :0], cam_xmat=view[:, :0])
    if case in ('switch', 'tail', 'invalid', 'behind', 'nonfinite'):
        raster = np.random.default_rng(178).uniform(.5, 6.5, (env, 2, 6, 8)).astype('f')
        if case == 'switch':
            points[:] = points[0]
            raster.fill(10.)
            raster[:, 0, 1, 5] = 3.
            raster[:3, 0, 1, 5] = [np.nan, np.inf, -1.]
        if case == 'tail':
            raster[-1].fill(.5)
            raster[0].fill(10.)
            raster[2, 0].fill(3.25)
            raster[4, 0].fill(0.)
        args['raster_depth'] = raster
    return args


def _compiled(kernel, batch, folder):
    from neuron_sim.runtime import conv as _conv

    compiler = compiled_support.fresh()
    compile_neff = compiler._compile_bir_to_neff

    def with_stats(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)

    compiler._compile_bir_to_neff = with_stats
    folder.mkdir()
    path, outputs = compiler.compile_trn2(kernel.function, *batch, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(path).stat().st_size > 0
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
    assert stats['instructions']['GpSimd'] >= 2
    return outputs


def _launch(level, args, tmp_path):
    from neuron_sim.sensors.models.marker_camera_view import kernel as marker
    from tests.support import kernel_contract_checks as _testing

    scene, data = marker.bind(**args)
    kernel = marker.build(scene)
    batches = []
    for idx, batch in enumerate(kernel.batches(data)):
        def execute(inputs, folder):
            if level == 'nki':
                with _testing.simulator_only():
                    return kernel.simulate_batch(*inputs)
            return _compiled(kernel, inputs, folder)

        outputs = execute(batch, tmp_path / str(idx))
        for bits in outputs[-2:]:
            assert bits.dtype == np.int32 and ((bits == 0) | (bits == 1)).all()
        if idx:
            assert data.nenv == 129
            changed = tuple(value.copy() for value in batch)
            for value in changed:
                value.reshape(128, -1)[1:] = -12345
            poisoned = execute(changed, tmp_path / 'poison')
            for before, after in zip(outputs, poisoned, strict=True):
                np.testing.assert_array_equal(before[0].view('u4'), after[0].view('u4'))
                assert not after[1:].any()
        batches.append(outputs)
    result = []
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        host = getattr(data, name)
        raw = np.concatenate(parts).reshape(-1, *host.shape[1:])[:data.nenv]
        assert raw.dtype == (np.int32 if host.dtype == bool else np.float32)
        result.append(raw.astype(host.dtype, copy=False))
    return marker.MarkerCameraView(*result)


def _thresholds(args, expected):
    depth = expected.depth.astype(float)
    rows = np.arange(len(depth))[:, None]
    cams = np.broadcast_to(args['camid'], depth.shape)
    shape = args['cam_xpos'].shape[:2]
    if not shape[1]:
        return
    safe = np.clip(cams, 0, shape[1] - 1)
    near = np.broadcast_to(args.get('near', 0.), shape)[rows, safe]
    far = np.broadcast_to(args.get('far', np.inf), shape)[rows, safe]
    col, row = np.moveaxis(expected.xy.astype(float), -1, 0)

    def close(value, threshold):
        return abs(value - threshold) < LIMIT * (abs(threshold) + 1)

    active = (expected.world != 0).any(-1) | (expected.camera != 0).any(-1)
    edges = active & (close(depth, 0) | close(depth, near) | close(depth, far))
    edges |= (depth > 0) & (close(col, 0) | close(col, args['width']) | close(row, 0) | close(row, args['height']))
    assert 100 * edges.sum() <= edges.size
    if 'raster_depth' in args:
        env, slot = np.nonzero(expected.valid)
        samples = args['raster_depth'][env, cams[env, slot], row[env, slot].astype(int), col[env, slot].astype(int)]
        edges = close(samples, 0) | close(samples, depth[env, slot])
        assert 100 * edges.sum() <= edges.size


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', CASES)
def test_observe(case, level, tmp_path):
    args = _scene(case)
    actual = _launch(level, args, tmp_path)
    expected = reference(**args)
    _thresholds(args, expected)
    for name in expected._fields:
        result, target = getattr(actual, name), getattr(expected, name)
        assert result.shape == target.shape and result.dtype == target.dtype
        if target.dtype == bool:
            np.testing.assert_array_equal(result, target)
        else:
            ratio = abs(result.astype(float) - target) / (LIMIT * (abs(target.astype(float)) + 1))
            assert ratio.max() <= 1, name
            np.testing.assert_array_equal(result[target == 0], target[target == 0])
    if case == 'switch':
        np.testing.assert_array_equal(actual.occluded, (args['camid'] == 0) & (np.arange(7)[:, None] >= 3))
    if case == 'single':
        np.testing.assert_array_equal(actual.xy[0, 0], [5.75, 1.5])
        assert actual.valid.all() and not actual.occluded.any()


@pytest.mark.simulator
def test_nki_marker_blocks():
    from neuron_sim.sensors.models.marker_camera_view import kernel as marker
    from tests.support import kernel_contract_checks as _testing

    args = _scene('single')
    count = 1034
    points = np.zeros((count, 3), np.float32)
    points[:, 0] = np.arange(count) / 256 - 2
    points[:, 2] = -4
    args.update(local_points=points, bodyid=np.arange(count) % 3 - 1)
    with _testing.simulator_only():
        actual = marker.run(**args)
    expected = reference(**args)
    _thresholds(args, expected)
    for result, target in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, target, strict=True)
