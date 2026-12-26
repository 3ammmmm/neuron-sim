"""Run the same layered picking cases in NKI and in the trn2 instruction simulator."""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.core.render_pick.reference import render_pick as reference
from neuron_sim.render.core.render_pick.reference import render_pick
from tests.support.chip_probe import resources


@pytest.fixture(scope='module')
def compiler():
    from tests.support import compiled

    return compiled.fresh()


def kernel_scene(nenv, slots=3):
    shape = (nenv, 2, 3, 4, slots)
    index = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    queries = np.array([[0, 0, 0], [1, 0, 0], [0, 3, 2], [1, 3, 2], [1, 2, 1], [0, 1, 2], [0, 0, 0]])
    return dict(depth=np.full(shape, np.arange(slots) + 1, np.float32), instance_id=index + 11,
                primitive_id=100000 - index, visible=np.ones(shape, bool), alpha_pass=np.ones(shape, bool),
                instance_layer=np.ones(shape, np.int32), camera_layer=[1, 3],
                cam_xpos=np.array([[1, 2, 3], [-2, 1, 4]], np.float32),
                cam_xmat=np.array([np.eye(3), [[0, 0, 1], [1, 0, 0], [0, 1, 0]]], np.float32),
                intrinsics=[[3.37, 4.37, 2, 1.5], [5.37, 2.37, 1, 2]], queries=np.tile(queries, (nenv, 1, 1)))


def kernel_check(actual, expected):
    for name in ('instance_id', 'primitive_id', 'valid'):
        assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True, err_msg=name)
    assert actual.world_pos.dtype == np.float32 and actual.world_pos.shape == expected.world_pos.shape
    assert np.isfinite(actual.world_pos).all()
    assert_array_equal(actual.world_pos[~expected.valid].view(np.uint32), 0)
    target = expected.world_pos.astype(np.float64)
    ratio = abs(actual.world_pos - target) / ((abs(target) + 1) * 16 * np.finfo(np.float32).eps)
    assert ratio.max() <= 1


def compiled_result(kernel, data, folder, compiler):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.core.render_pick import kernel as render_pick

    batches = []
    for batch, args in enumerate(kernel.batches(data)):
        directory = folder / str(batch)
        directory.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(directory),
                                                  simulate_compiled=True)
        report = resources(directory)
        assert Path(neff).stat().st_size == report['neff_bytes'] > 0
        assert report['instructions'] == kernel.instructions and kernel.instructions['DMA'] == 17
        assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
        counts = compiler.instruction_counts(directory)
        assert counts['POOL_BUFFER_LOAD'] == counts['GATHER'] == 12 * kernel.G
        for output, width, dtype in zip(outputs, (1, 1, 1, 3), (np.int32, np.int32, np.int32, np.float32), strict=True):
            assert output.shape == (128, kernel.G, data.queries.shape[1], width) and output.dtype == dtype
        assert np.isin(outputs[2], [0, 1]).all()
        batches.append(outputs)
    values = []
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        target = getattr(data, name)
        array = np.concatenate(parts).reshape(-1, *target.shape[1:])[:data.nenv]
        values.append(array.astype(target.dtype, copy=False))
    return render_pick.RenderPick(*values)


@pytest.fixture(params=['nki', 'compiled'])
def run(request, tmp_path, compiler):
    from neuron_sim.render.core.render_pick import kernel as render_pick

    def execute(*frames, group=1):
        kernel = None
        for number, frame in enumerate(frames):
            spec, data = render_pick.bind(**frame)
            if kernel is None:
                kernel = render_pick.build(spec, G=group)
                assert kernel.reads == render_pick.BINDING.reads and kernel.writes == render_pick.RenderPick._fields
                assert kernel.instructions['GpSimd'] > 0
            if request.param == 'nki':
                actual = kernel.simulate(data)
            else:
                actual = compiled_result(kernel, data, tmp_path / str(number), compiler)
            kernel_check(actual, reference(**frame))
        return actual
    return execute


@pytest.mark.simulator
@pytest.mark.compiled
def test_edges_and_outside(run):
    frame = kernel_scene(1, 1)
    frame['queries'] = [[[-1, 0, 0], [2, 0, 0], [0, -1, 0], [0, 4, 0], [1, 0, -1], [0, 0, 3],
                         [0, 2**32, 0], [1, 3, 2], [0, 0, 0]]]
    actual = run(frame)
    assert_array_equal(actual.instance_id, [[-1] * 7 + [34, 11]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_transparent_and_hidden(run):
    frame = kernel_scene(7)
    frame['alpha_pass'][..., 0] = False
    frame['visible'][:, 0, ..., 1] = False
    frame['instance_layer'][:, 1, ..., 1] = 4
    frame['primitive_id'][0, 0, 0, 0, 2] = -1
    frame['instance_id'][1, 1, 0, 0, 2] = -1
    actual = run(frame)
    assert_array_equal(actual.instance_id[0, :2], [-1, 49])


@pytest.mark.simulator
@pytest.mark.compiled
def test_background_and_nonfinite(run):
    frame = kernel_scene(7, 4)
    frame['depth'][...] = [np.nan, np.inf, -1, 0]
    frame['depth'][2, 1, 0, 0, 3] = 1.25
    frame['depth'][3, 0, 0, 0, 0] = -np.inf
    frame['camera_layer'] = [0, 1]
    assert run(frame).valid.sum() == 1


@pytest.mark.simulator
@pytest.mark.compiled
def test_exact_tie_and_layer_bits(run):
    frame = kernel_scene(1, 4)
    frame['depth'].fill(2)
    frame['instance_id'][...] = [16777217, 16777216, 16777216, 3]
    frame['primitive_id'][...] = [0, 2147483647, 2147483646, 4]
    frame['instance_layer'][...] = [-2147483648, -2147483648, -2147483648, 2]
    frame['camera_layer'] = [-2147483648, 2]
    actual = run(frame)
    assert_array_equal(actual.instance_id[0, :2], [16777216, 3])
    assert_array_equal(actual.primitive_id[0, :2], [2147483646, 4])


@pytest.mark.simulator
@pytest.mark.compiled
def test_inclusive_clip(run):
    frame = kernel_scene(1)
    frame.update(near=[2, .5], far=[3, 1])
    frame['depth'][:, 0, 0, 0] = [4, 5, 3]
    frame['depth'][:, 1, 2, 3] = [2, 3, 4]
    actual = run(frame)
    assert_array_equal(actual.instance_id[0, :4], [13, 47, 45, -1])


@pytest.mark.simulator
@pytest.mark.compiled
def test_switch_camera_no_bleed(run):
    first, second = kernel_scene(7), kernel_scene(7)
    second['queries'][..., 0] ^= 1
    second['queries'][..., 1] = 3 - second['queries'][..., 1]
    second['cam_xpos'][1] = [-7, 2, 3]
    second['intrinsics'][1] = [6.2, 4.1, 1.5, 1.25]
    second['cam_xmat'][1] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    second['depth'][:, 0] = np.nan
    second['depth'][:, 1] *= 2
    second['instance_id'][:, 1] += 500
    actual = run(first, second)
    assert_array_equal(actual.valid[0], [True, False, True, False, False, True, True])


@pytest.mark.simulator
@pytest.mark.compiled
def test_depth_crossing(run):
    frame = kernel_scene(129, 2)
    delta = np.arange(-64, 65, dtype=np.float32) / 256
    frame['depth'][..., 0] = (2 + delta)[:, None, None, None]
    frame['instance_id'][...] = [91, 10]
    frame['queries'] = np.tile([[0, 1, 1], [1, 1, 1]], (129, 1, 1))
    threshold = 2 * np.count_nonzero(abs(delta) < 16 * np.finfo(np.float32).eps * 3)
    assert threshold <= .01 * 258
    actual = run(frame, group=2)
    assert_array_equal(actual.instance_id[:, 0], np.where(delta < 0, 91, 10))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('group', [1, 2])
def test_projection_tail_batch(run, group):
    frame = kernel_scene(129)
    rng = np.random.default_rng(171)
    frame['queries'] = rng.integers([0, 0, 0], [2, 4, 3], (129, 11, 3))
    frame['cam_xpos'] = rng.uniform(-2, 2, (129, 2, 3)).astype(np.float32)
    frame['depth'] = rng.uniform(.25, 8, frame['depth'].shape).astype(np.float32)
    actual = run(frame, group=group)
    assert actual.valid.all()


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_scene(dtype, shape=(1, 1, 2, 3, 1)):
    return dict(depth=np.full(shape, 2, dtype), instance_id=np.zeros(shape, np.int32),
                primitive_id=np.zeros(shape, np.int32), visible=np.ones(shape, bool),
                alpha_pass=np.ones(shape, bool), instance_layer=np.ones(shape, np.int32),
                camera_layer=1, cam_xpos=[0, 0, 0], cam_xmat=np.eye(3), intrinsics=[2, 4, 1.5, 1])


def reference_check(result, ids, faces, world, dtype):
    np.testing.assert_array_equal(result.instance_id, np.asarray(ids, np.int32), strict=True)
    np.testing.assert_array_equal(result.primitive_id, np.asarray(faces, np.int32), strict=True)
    np.testing.assert_array_equal(result.valid, np.asarray(ids) >= 0, strict=True)
    np.testing.assert_array_equal(result.world_pos, np.asarray(world, dtype), strict=True)


def test_neighbor_identity_map(dtype):
    data = reference_scene(dtype)
    data['instance_id'].flat[:] = [91, 0, 72, 18, -1, 46]
    data['primitive_id'].flat[:] = [6, 9, 2, 0, 1, 8]
    data['depth'].flat[:] = [1, 2, 3, 4, 5, 6]
    queries = [[[0, 2, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 0, 0]]]
    result = render_pick(**data, queries=queries)
    reference_check(result, [[46, -1, 18, 91, 0, 72, 91]], [[8, -1, 0, 6, 9, 2, 6]],
                    [[[3, -.75, -6], [0, 0, 0], [-2, -.5, -4], [-.5, .125, -1],
                      [0, .25, -2], [1.5, .375, -3], [-.5, .125, -1]]], dtype)


def test_outside_does_not_wrap_or_clamp(dtype):
    data = reference_scene(dtype)
    queries = [[[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 3, 0], [0, 0, -1], [0, 0, 2], [0, 1, 0]]]
    result = render_pick(**data, queries=queries)
    reference_check(result, [[-1] * 6 + [0]], [[-1] * 6 + [0]], [[[0, 0, 0]] * 6 + [[0, .25, -2]]], dtype)


@pytest.mark.parametrize('field,value', [('visible', False), ('alpha_pass', False), ('instance_layer', 4),
                                         ('instance_id', -1), ('primitive_id', -1), ('depth', np.nan),
                                         ('depth', np.inf), ('depth', 0), ('depth', -1)])
def test_reject_front_then_clear_frame(dtype, field, value):
    data = reference_scene(dtype, (1, 1, 1, 1, 3))
    data['depth'][...] = [4, 1, 2]
    data['instance_id'][...] = [1, 2, 9]
    data['primitive_id'][...] = [5, 6, 7]
    data[field][..., 1] = value
    data['queries'] = [[[0, 0, 0]]]
    reference_check(render_pick(**data), [[9]], [[7]], [[[-1, .25, -2]]], dtype)
    data[field][...] = value
    reference_check(render_pick(**data), [[-1]], [[-1]], [[[0, 0, 0]]], dtype)


@pytest.mark.parametrize('order', [[0, 1, 2, 3], [3, 2, 1, 0]])
def test_ties_and_camera_masks(dtype, order):
    data = reference_scene(dtype, (1, 3, 1, 1, 4))
    data['instance_id'][...] = np.array([8, 5, 5, 2])[order]
    data['primitive_id'][...] = np.array([0, 6, 3, 1])[order]
    data['instance_layer'][...] = np.array([1, 3, 1, 4])[order]
    data['camera_layer'] = [1, 2, 0]
    result = render_pick(**data, queries=[[[0, 0, 0], [1, 0, 0], [2, 0, 0]]])
    reference_check(result, [[5, 5, -1]], [[3, 6, -1]], [[[-1, .25, -2], [-1, .25, -2], [0, 0, 0]]], dtype)


def test_layer_crossing(dtype):
    data = reference_scene(dtype, (129, 2, 1, 1, 4))
    offset = np.arange(-64, 65, dtype=dtype) / 64
    data['depth'][..., 0] = .5
    data['depth'][..., 1] = 1
    data['depth'][..., 2] = (2 + offset)[:, None, None, None]
    data['instance_id'][...] = [1, 7, 41, 13]
    data['primitive_id'][...] = [3, 4, 5, 6]
    data['alpha_pass'][..., 0] = False
    data['instance_layer'][...] = [3, 4, 1, 3]
    data['camera_layer'] = [1, 2]
    queries = np.broadcast_to([[0, 0, 0], [1, 0, 0]], (129, 2, 3))
    result = render_pick(**data, queries=queries)
    front = (offset[:, None] < 0) & (queries[..., 0] == 0)
    distance = np.where(front, 2 + offset[:, None], 2)
    world = distance[..., None] * np.array([-.5, .125, -1], dtype)
    reference_check(result, np.where(front, 41, 13), np.where(front, 5, 6), world, dtype)
    if dtype == np.float32:
        threshold = np.count_nonzero(abs(offset) < 16 * np.finfo(dtype).eps * (2 + 1))
        assert threshold <= .01 * front.size


def test_camera_clip_endpoints(dtype):
    data = reference_scene(dtype, (1, 2, 1, 3, 2))
    data['depth'][...] = [[1, 2], [4, 6], [7, 8]]
    data['instance_id'][...] = [6, 7]
    data['primitive_id'][...] = [4, 5]
    queries = [[[0, 0, 0], [0, 1, 0], [0, 2, 0], [1, 0, 0], [1, 1, 0], [1, 2, 0]]]
    result = render_pick(**data, queries=queries, near=[2, 5], far=[4, 8])
    reference_check(result, [[7, 6, -1, -1, 7, 6]], [[5, 4, -1, -1, 5, 4]],
                    [[[-1, .25, -2], [0, .5, -4], [0, 0, 0], [0, 0, 0], [0, .75, -6], [3.5, .875, -7]]], dtype)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_projection_round_trip(dtype, nenv):
    rng = np.random.default_rng(71)
    shape = (nenv, 3, 5, 8, 1)
    data = reference_scene(dtype, shape)
    data['instance_id'] = rng.permutation(np.prod(shape)).reshape(shape).astype(np.int32)
    data['primitive_id'] = rng.integers(0, 500, shape, dtype=np.int32)
    data['depth'] = rng.integers(1, 64, shape).astype(dtype) / 8
    data['cam_xpos'] = rng.integers(-16, 16, (nenv, 3, 3)).astype(dtype) / 4
    data['cam_xmat'] = np.array([np.eye(3), [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
                                 [[0, -1, 0], [1, 0, 0], [0, 0, 1]]], dtype)
    data['intrinsics'] = np.array([[4, 8, 4, 2.5], [8, 2, 3.25, 2], [2, 4, 5, 1.75]], dtype)
    if dtype == np.float32:
        data['intrinsics'][:, :2] += .37
    queries = rng.integers([0, 0, 0], [3, 8, 5], (nenv, 19, 3))
    result = render_pick(**data, queries=queries)
    assert result.world_pos.dtype == dtype
    assert result.valid.all()
    max_ratio = 0.
    for env, query in np.ndindex(queries.shape[:2]):
        camera, column, row = queries[env, query]
        pixel = (env, camera, row, column, 0)
        assert result.instance_id[env, query] == data['instance_id'][pixel]
        assert result.primitive_id[env, query] == data['primitive_id'][pixel]
        pose = np.eye(4)
        pose[:3, :3] = data['cam_xmat'][camera]
        pose[:3, 3] = data['cam_xpos'][env, camera]
        fx, fy, cx, cy = data['intrinsics'][camera].astype(float)
        projection = np.array([[fx, 0, -cx, 0], [0, -fy, -cy, 0], [0, 0, -1, 0]]) @ np.linalg.inv(pose)
        distance = float(data['depth'][pixel])
        target = np.array([column + .5, row + .5, 1]) * distance
        actual = result.world_pos[env, query].astype(float)
        projected = projection @ np.append(actual, 1)
        np.testing.assert_array_equal(np.floor(projected[:2] / projected[2]), [column, row])
        assert projected[2] == distance
        if dtype == np.float64:
            np.testing.assert_array_equal(projected, target)
        else:
            reference = np.linalg.solve(projection[:, :3], target - projection[:, 3])
            ratio = abs(actual - reference) / ((abs(reference) + 1) * 16 * np.finfo(np.float32).eps)
            max_ratio = max(max_ratio, ratio.max())
            assert np.all(ratio <= 1)


@pytest.mark.parametrize('cameras,slots,count', [(0, 1, 2), (1, 0, 2), (1, 3, 0)])
def test_empty(dtype, cameras, slots, count):
    data = reference_scene(dtype, (1, cameras, 1, 1, slots))
    result = render_pick(**data, queries=np.zeros((1, count, 3), int))
    reference_check(result, [[-1] * count], [[-1] * count], np.zeros((1, count, 3)), dtype)
