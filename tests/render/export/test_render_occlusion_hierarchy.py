"""Full-resolution witnesses independent of hierarchical depth reduction.

Compare every device pyramid cell and submission field with the reference.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.render.core.raster import reference as raster
from neuron_sim.render.export.render_occlusion_hierarchy.reference import build_depth_hierarchy, render_occlusion_hierarchy
from neuron_sim.render.export.render_visibility.reference import render_visibility
from tests.support.chip_probe import resources
from tests.support.compiled import namespace

REFERENCE_PINHOLE = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, -2], [0, 0, -1, 0]], float)
LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize('height,width', [(1, 1), (1, 13), (7, 1), (5, 9), (8, 4)])
def test_every_cell_from_base_pixels(dtype, height, width):
    depth = np.arange(1, 4 * height * width + 1, dtype=dtype).reshape(2, 2, height, width) / 8
    valid = np.ones_like(depth, bool)
    valid[0, 0, -1, -1] = False
    depth[0, 1, 0, 0] = -1
    levels = build_depth_hierarchy(depth, valid)
    assert len(levels) == (max(height, width) - 1).bit_length() + 1
    base = depth.astype(float)
    base[~valid | (base < 0)] = np.inf
    for number, image in enumerate(levels):
        step = 2**number
        assert image.dtype == dtype
        assert image.shape == (2, 2, -(-height // step), -(-width // step))
        for row, col in np.ndindex(image.shape[-2:]):
            block = base[..., row*step:(row+1)*step, col*step:(col+1)*step]
            assert_array_equal(image[..., row, col], block.max(axis=(-2, -1)))


def query(boxes, depth, valid):
    bounds = np.array([boxes], depth.dtype)
    mask = np.ones((1, 1, len(boxes)), bool)
    return render_occlusion_hierarchy(bounds, mask, np.arange(len(boxes)), REFERENCE_PINHOLE[None, None], depth, valid)


@pytest.mark.parametrize('row,col', [(3, 3), (3, 4), (4, 3), (4, 4)])
def test_one_exposed_pixel_among_four_cells(dtype, row, col):
    depth = np.full((1, 1, 8, 8), 2, dtype)
    valid = np.ones_like(depth, bool)
    boxes = [[0, 0, -5, .75, .75, 1]]
    hidden = query(boxes, depth, valid)
    assert hidden.level.item() == 1
    assert hidden.count.item() == 0
    depth[0, 0, row, col] = 6
    exposed = query(boxes, depth, valid)
    assert exposed.visible.item() and exposed.instance_id.item() == 0
    assert exposed.level.item() == 1


@pytest.mark.parametrize('sample,hit', [(2, False), (-1, True), (0, True), (np.nan, True), (np.inf, True)])
def test_hole_at_odd_bottom_right(dtype, sample, hit):
    depth = np.full((1, 1, 5, 9), 2, dtype)
    valid = np.ones_like(depth, bool)
    boxes = [[4, -4, -4, 1.25, 1.25, 0], [-4, 4, -4, 1.25, 1.25, 0]]
    assert_array_equal(query(boxes, depth, valid).visible, [[[False, False]]])
    depth[0, 0, -1, -1] = sample
    valid[0, 0, -1, -1] = hit
    result = query(boxes, depth, valid)
    assert_array_equal(result.visible, [[[True, False]]])
    assert_array_equal(result.level, [[[1, 1]]])


def test_near_plane_eye_and_nearest_corner():
    depth = np.full((1, 1, 9, 9), .25)
    boxes = [[0, 0, -distance, .125, .125, 1] for distance in (0, 1.5, 2, 3, 4)]
    result = query(boxes, depth, depth > 0)
    assert_array_equal(result.level, [[[-1, -1, -1, 0, 0]]])
    assert_array_equal(result.visible, [[[True, True, True, False, False]]])
    depth.fill(2)
    result = query(boxes, depth, depth > 0)
    assert_array_equal(result.visible, [[[True, True, True, True, False]]])


def test_rotated_view_depth_threshold():
    depth = np.full((129, 1, 9, 9), 2.5, np.float32)
    depth[64] = 3
    depth[65:] = 3.5
    view = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 2], [0, 0, 0, 1]])
    clip = np.tile(REFERENCE_PINHOLE @ view, (129, 1, 1, 1))
    boxes = np.tile(np.array([6, 0, 0, 1, .125, .125], np.float32), (129, 1, 1))
    mask = np.ones((129, 1, 1), bool)
    result = render_occlusion_hierarchy(boxes, mask, 91, clip, depth, depth > 0)
    samples = depth[:, 0, 4, 4].astype(float)
    close = abs(samples - 3) < LIMIT * 4
    assert close.sum() == 1 and close.mean() <= .01
    assert_array_equal(result.visible[:, 0, 0], samples >= 3)
    assert_array_equal(result.level, np.zeros_like(mask, np.int32))


def test_near_intersections_and_empty_viewport(dtype):
    depth = np.full((1, 1, 7, 7), .25, dtype)
    boxes = [[0, 0, -1.25, 1, 1, .5], [0, 0, -.5, 1, 1, 1], [5, 0, -3, .25, .25, .25]]
    result = query(boxes, depth, depth > 0)
    assert_array_equal(result.level, [[[-1, -1, -1]]])
    assert_array_equal(result.source, [[[0, 1, 2]]])


def test_raster_to_visible_submission(dtype):
    scene = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <geom type="plane" pos="0 0 -3" size="0 0 .1"/>
        <camera pos="0 0 0" fovy="90" resolution="9 9"/>
    </worldbody></mujoco>''')
    model = loader.put_model(scene).cast(dtype)
    states = testing.staged(scene, testing.states(scene, 1, seed=0), 'mj_forward')
    frame = raster.run(model, loader.put_data(scene, states, model, dtype))
    transforms = np.tile(np.eye(4, dtype=dtype), (1, 5, 1, 1))
    transforms[0, :, 2, 3] = [-5, -2, -2, -6, -3.25]
    ids = [50, 92, 7, 33, 12]
    clip = REFERENCE_PINHOLE[None, None]
    inputs = render_visibility(transforms, [0, 0, 0, .25, .25, .5], clip, ids, [1, 1, 2, 1, 1], 1, True)
    result = render_occlusion_hierarchy(inputs.world_aabb, inputs.visible, ids, clip,
                                        frame.raster_depth, frame.raster_geomid >= 0)
    assert_array_equal(inputs.visible, [[[True, True, False, True, True]]])
    assert_array_equal(result.visible, [[[False, True, False, False, True]]])
    assert result.level[0, 0, 2] == -1
    assert_array_equal(result.instance_id, [[[92, 12, -1, -1, -1]]])
    assert_array_equal(result.source, [[[1, 4, -1, -1, -1]]])
    assert result.count.item() == 2


def exhaustive(box, offset, depth, valid):
    """Project axis intervals analytically; scan original pixels, never mip cells."""
    center_x, center_y, center_z, half_x, half_y, half_z = box
    height, width = depth.shape
    near, far = -center_z - half_z, -center_z + half_z
    horizontal = [(center_x + offset + delta) / distance for delta in (-half_x, half_x) for distance in (near, far)]
    vertical = [(-center_y + delta) / distance for delta in (-half_y, half_y) for distance in (near, far)]
    edges = np.array([1 + min(horizontal), 1 + max(horizontal), 1 + min(vertical), 1 + max(vertical)])
    edges *= [width / 2, width / 2, height / 2, height / 2]
    close = np.any(abs(edges - edges.round()) < LIMIT * (abs(edges.round()) + 1))
    left, right, top, bottom = np.clip(edges, 0, [width, width, height, height])
    rows, cols = np.indices(depth.shape)
    inside = (cols + 1 > left) & (cols < right) & (rows + 1 > top) & (rows < bottom)
    exposed = ~valid | (depth >= near)
    close |= np.any(inside & valid & (abs(depth - near) < LIMIT * (near + 1)))
    span = max(inside.any(axis=0).sum(), inside.any(axis=1).sum())
    level = int(span - 1).bit_length()
    block = 2**level
    covered = ((cols // block < right / block) & (cols // block + 1 > left / block)
               & (rows // block < bottom / block) & (rows // block + 1 > top / block))
    return level, np.any(inside & exposed), np.any(covered & exposed), close


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_views_against_full_resolution(dtype, nenv):
    rng = np.random.default_rng(860 + nenv)
    boxes = np.empty((nenv, 13, 6), dtype)
    boxes[..., :2] = rng.integers(-15, 16, boxes[..., :2].shape) / 4
    boxes[..., 2] = rng.choice([-5, -9], boxes.shape[:2])
    boxes[..., 3:5] = rng.integers(0, 12, boxes[..., 3:5].shape) / 4 + .1875
    boxes[..., 5] = 1
    ids = rng.permutation(nenv * 13).reshape(nenv, 13) + 100
    clip = np.tile(REFERENCE_PINHOLE.astype(dtype), (nenv, 2, 1, 1))
    clip[:, 1, 0, 3] = .125
    mask = rng.random((nenv, 2, 13)) > .15
    depth = rng.choice([2.25, 5.75, 9.25], (nenv, 2, 11, 17), p=[.94, .05, .01]).astype(dtype)
    valid = rng.random(depth.shape) > .01
    result = render_occlusion_hierarchy(boxes, mask.copy(), ids, clip, depth, valid)
    expected = np.zeros_like(mask)
    levels = np.full(mask.shape, -1, np.int32)
    witnesses = threshold = 0
    for env, camera, index in zip(*np.nonzero(mask), strict=True):
        view = env, camera
        level, exposed, submit, close = exhaustive(boxes[env, index].astype(float), camera / 8,
                                                  depth[view].astype(float), valid[view])
        levels[env, camera, index] = level
        expected[env, camera, index] = submit
        threshold += int(close)
        if exposed:
            witnesses += 1
            assert result.visible[env, camera, index]
    assert threshold == 0
    assert witnesses and np.any(mask & ~expected)
    assert_array_equal(result.visible, expected)
    assert_array_equal(result.level, levels)
    assert_array_equal(result.count, expected.sum(axis=-1))
    for env, camera in np.ndindex(mask.shape[:2]):
        selected = np.flatnonzero(expected[env, camera])
        padding = (0, 13 - len(selected))
        assert_array_equal(result.source[env, camera], np.pad(selected, padding, constant_values=-1))
        assert_array_equal(result.instance_id[env, camera], np.pad(ids[env, selected], padding, constant_values=-1))


@pytest.mark.parametrize('cameras,instances', [(0, 4), (2, 0), (2, 4)])
def test_empty_axes_and_full_submission(cameras, instances):
    mask = np.ones((1, cameras, instances), bool)
    depth = np.full((1, cameras, 1, 1), -1.)
    boxes = np.tile([0., 0, -4, 1, 1, 1], (1, instances, 1))
    ids = np.arange(instances)[::-1]
    result = render_occlusion_hierarchy(boxes, mask, ids, np.tile(REFERENCE_PINHOLE, (1, cameras, 1, 1)), depth, depth > 0)
    assert_array_equal(result.visible, mask)
    assert_array_equal(result.count, np.full((1, cameras), instances))
    assert_array_equal(result.instance_id, np.broadcast_to(ids, mask.shape))


KERNEL_PINHOLE = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, -2], [0, 0, -1, 0]], np.float32)
CASES = {
    'four_cells': (5, 1, 8, 8), 'odd': (7, 1, 5, 9), 'near': (1, 1, 9, 9),
    'cross_batch': (129, 1, 5, 7), 'mixed_views': (7, 2, 6, 11), 'singleton': (1, 1, 1, 1),
    'row': (3, 1, 1, 13), 'column': (4, 1, 7, 1), 'empty_mask': (2, 1, 4, 4),
    'full': (3, 1, 3, 5), 'no_instances': (2, 1, 5, 7), 'rotated': (101, 1, 9, 9),
    'wide': (7, 1, 5, 7), 'invalid_projection': (3, 1, 4, 7),
}


def _inputs(case):
    env, cameras, height, width = CASES[case]
    rng = np.random.default_rng(186)
    depth = np.full((env, cameras, height, width), 2, np.float32)
    valid = np.ones_like(depth, bool)
    clip = np.tile(KERNEL_PINHOLE, (env, cameras, 1, 1))
    boxes = [[0, 0, -5, .75, .75, 1], [4, -4, -4, 1.25, 1.25, 0], [-4, 4, -4, 1.25, 1.25, 0],
             [0, 0, -1.25, .1, .1, .5], [0, 0, 0, .1, .1, 1], [8, 0, -3, .1, .1, .25],
             [0, 0, -4, 10, 10, .1], [0, 0, -1.7, .1, .1, .1]]
    if case == 'four_cells':
        for index, (row, col) in enumerate(np.ndindex(2, 2), 1):
            depth[index, 0, 3 + row, 3 + col] = 6
    elif case == 'odd':
        depth[:, 0, -1, -1] = [2, 0, -1, np.nan, np.inf, -np.inf, 2]
        valid[-1, 0, -1, -1] = False
    elif case == 'near':
        boxes = [[0, 0, -distance, .125, .125, 1] for distance in (0, 1.5, 2, 3, 4)]
    elif case == 'rotated':
        boxes = [[6, 0, 0, 1, .125, .125]]
        clip[:] = KERNEL_PINHOLE @ np.array([[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 2], [0, 0, 0, 1]], np.float32)
        depth[50] = 3
        depth[51:] = 3.5
    elif case == 'full':
        valid.fill(False)
    elif case == 'no_instances':
        boxes = []
    elif case == 'wide':
        boxes = (boxes * 17)[:129]
    elif case == 'invalid_projection':
        clip[0, 0, 1, 3] = np.nan
        clip[1, 0, 3, 3] = np.inf
    bounds = np.tile(np.asarray(boxes, np.float32).reshape(-1, 6), (env, 1, 1))
    mask = np.ones((env, cameras, len(boxes)), bool)
    if case in ('mixed_views', 'cross_batch', 'row', 'column', 'wide'):
        bounds[..., :3] += rng.uniform(-.45, .45, bounds[..., :3].shape)
        clip[:, -1, 0, 3] = rng.uniform(-1, 1, env)
        depth[:] = rng.uniform(.1, 5, depth.shape)
        valid[:] = rng.random(depth.shape) > .09
        mask[:] = rng.random(mask.shape) > .27
    if case == 'empty_mask':
        mask.fill(False)
    if case == 'cross_batch':
        mask[0] = False
        mask[128] = True
    ids = 2147483647 - np.arange(env * len(boxes), dtype=np.int32).reshape(env, -1) * 751
    if case == 'full':
        ids[:, :3] = [-2147483648, 16777217, 16777217]
    return bounds, mask, ids, clip, depth, valid


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('backend', ['nki', 'trn2'])
@pytest.mark.parametrize('case', CASES)
def test_submission(case, backend, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export.render_occlusion_hierarchy import kernel as device

    inputs = _inputs(case)
    expected = render_occlusion_hierarchy(*inputs)
    levels = build_depth_hierarchy(*inputs[-2:])
    spec, frame = device.bind(*inputs)
    group = 2 if case == 'column' else 1
    kernel = device.build(spec, G=group)
    assert kernel is device.build(spec, G=group)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY

    def compiled(*args):
        folder = tmp_path_factory.mktemp('occlusion')
        compile_trn2 = namespace()['compile_trn2']
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
        assert report['instructions']['DMA'] <= kernel.instructions['DMA']
        return outputs

    if backend == 'trn2':
        actual = kernel.execute(frame, compiled)
    elif group == 1:
        actual, info = _conv.run_segment(spec, frame, device.BINDING.segment)
        assert info['executed'] == 'simulator'
        assert info['instructions']['DMA'] == kernel.instructions['DMA'] * ((frame.nenv + 127) // 128)
    else:
        actual = kernel.simulate(frame)
    for index, (image, reference) in enumerate(zip(actual.hierarchy, levels, strict=True)):
        np.testing.assert_array_equal(image, reference, strict=True, err_msg=f'level {index}')
    for name in expected._fields:
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True, err_msg=name)
    if case == 'four_cells':
        np.testing.assert_array_equal(actual.visible[:, 0, 0], [False, True, True, True, True])
    elif case == 'odd':
        np.testing.assert_array_equal(actual.visible[:, 0, 1], [False] + [True] * 6)
    elif case == 'near':
        np.testing.assert_array_equal(actual.level[0, 0], [-1, -1, -1, 0, 0])
        np.testing.assert_array_equal(actual.source[0, 0], [0, 1, 2, 3, -1])
    elif case == 'rotated':
        samples = inputs[-2][:, 0, 4, 4]
        close = abs(samples - 3) < 16 * np.finfo(np.float32).eps * 4
        assert close.sum() == 1 and close.mean() <= .01
        np.testing.assert_array_equal(actual.visible[:, 0, 0], samples >= 3)
