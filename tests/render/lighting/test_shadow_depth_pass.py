"""Independent world-ray intersections and exact shadow-map boundary cases.

Common physical inputs, closed-form checks and float32 shadow map comparisons.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from tests.support import fixtures as testing
from neuron_sim.render.lighting.shadow_depth_pass.reference import shadow_depth_pass
from neuron_sim.render.lighting.shadow_filter.reference import shadow_filter


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


VIEW = np.eye(4)[None]
ORTHO = np.array([[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -0.5, -1.5], [0, 0, 0, 1]]])
PERSPECTIVE = np.array([[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1.5, -2.5], [0, 0, -1, 0]]])


def face(distance):
    return [(-4, -4, -distance), (4, -4, -distance), (0, 4, -distance)]


def ray_map(triangles, view, projection, near, far, height, width):
    matrix = projection.astype(float) @ view.astype(float)
    inverse = np.linalg.inv(matrix)
    depth = np.ones((height, width))
    valid = np.zeros_like(depth, bool)
    triangles = triangles.astype(float)
    for row, col in np.ndindex(depth.shape):
        horizontal = (col + 0.5) / width * 2 - 1
        vertical = 1 - (row + 0.5) / height * 2
        ends = inverse @ [[horizontal] * 2, [vertical] * 2, [-1, 1], [1, 1]]
        origin, end = (ends[:3] / ends[3]).T
        for first, second, third in triangles:
            system = np.column_stack((second - first, third - first, origin - end))
            if np.linalg.det(system) == 0:
                continue
            alpha, beta, fraction = np.linalg.solve(system, origin - first)
            if min(alpha, beta, 1 - alpha - beta) < 0 or not 0 <= fraction <= 1:
                continue
            point = np.append(origin + fraction * (end - origin), 1)
            if near <= -(view @ point)[2] <= far:
                clip = matrix @ point
                depth[row, col] = min(depth[row, col], (1 + clip[2] / clip[3]) / 2)
                valid[row, col] = True
    return depth, valid


@pytest.mark.parametrize('projection', [ORTHO, PERSPECTIVE], ids=['ortho', 'perspective'])
@pytest.mark.parametrize('tip', [0.31, -0.42, -2.16, -6.25])
def test_world_rays(dtype, projection, tip):
    world = np.array([[[[-1.34, -0.88, -2.23], [1.56, -1.21, -3.75], [0.18, 1.52, tip]]]], dtype)
    views = np.repeat(VIEW, 2, axis=0).astype(dtype)
    views[1, :3] = [[0.8, 0, 0.6, 1.75], [0, 1, 0, 0.22], [-0.6, 0, 0.8, -0.63]]
    projections = np.repeat(projection, 2, axis=0).astype(dtype)
    projections[1, 0, 2] = 0.13
    result = shadow_depth_pass(world, views, projections, [1, 1.25], [5, 4.5], True, 13, 17)
    assert result.depth.dtype == dtype and result.valid.dtype == np.bool_
    for light in range(2):
        expected, mask = ray_map(world[0], views[light], projections[light], [1, 1.25][light], [5, 4.5][light], 13, 17)
        assert mask.any() and not mask.all()
        assert_array_equal(result.valid[0, light], mask)
        testing.assert_fields({'raster_depth': result.depth[0, light]}, {'raster_depth': expected},
                              'raster', dtype=dtype)


@pytest.mark.parametrize(('distance', 'hit', 'depth'), [(0.5, False, 1), (1, True, 0), (5, True, 1), (6, False, 1)])
def test_closed_planes(dtype, distance, hit, depth):
    result = shadow_depth_pass(np.array([[face(distance)]], dtype), VIEW, ORTHO, 1, 5, True, 3, 5)
    assert_array_equal(result.valid, hit)
    assert_array_equal(result.depth, depth)


@pytest.mark.parametrize('reverse', [False, True])
def test_closed_edges_and_winding(dtype, reverse):
    world = np.array([[[(-0.75, 0.75, -2), (0.75, 0.75, -2), (-0.75, -0.75, -2)]]], dtype)
    if reverse:
        world = world[:, :, ::-1]
    result = shadow_depth_pass(world, VIEW, ORTHO, 1, 5, True, 4, 4)
    mask = np.fliplr(np.triu(np.ones((4, 4), bool)))
    assert_array_equal(result.valid[0, 0], mask)
    assert_array_equal(result.depth[0, 0], np.where(mask, 0.25, 1))


def test_clip_with_two_vertices_outside(dtype):
    world = np.array([[[(-2, -1, 0), (2, -1, 0), (0, 1, -4)]]], dtype)
    result = shadow_depth_pass(world, VIEW, ORTHO, 2, 3, True, 5, 1)
    assert_array_equal(result.valid.ravel(), [False, True, True, False, False])
    assert result.depth[0, 0, 2, 0] == 0.25


@pytest.mark.parametrize('reverse', [False, True])
def test_opposing_lights_reverse_depth(dtype, reverse):
    world = np.array([[face(2), face(3)]], dtype)
    if reverse:
        world = world[:, ::-1]
    views = np.repeat(VIEW, 2, axis=0)
    views[1] = [[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, -6], [0, 0, 0, 1]]
    result = shadow_depth_pass(world, views, np.repeat(ORTHO, 2, axis=0), 1, 5, True, 1, 1)
    assert_array_equal(result.valid, True)
    assert_array_equal(result.depth.ravel(), [0.25, 0.5])


def test_intersecting_faces_swap_winner_per_pixel(dtype):
    world = np.array([[face(3), face(3)]], dtype)
    world[0, 0, :, 2] += world[0, 0, :, 0]
    world[0, 1, :, 2] -= world[0, 1, :, 0]
    result = shadow_depth_pass(world, VIEW, ORTHO, 1, 5, True, 1, 4)
    assert_array_equal(result.valid, True)
    assert_array_equal(result.depth.ravel(), [5/16, 7/16, 7/16, 5/16])


def test_projection_rejects_negative_w_and_outside_ndc(dtype):
    world = np.array([[face(3)]], dtype)
    projections = np.repeat(ORTHO, 3, axis=0)
    projections[0] *= -1
    projections[1, 2, 3] += 2
    projections[2, 2, 3] -= 2
    result = shadow_depth_pass(world, np.repeat(VIEW, 3, axis=0), projections, 1, 5, True, 2, 2)
    assert_array_equal(result.valid, False)
    assert_array_equal(result.depth, 1)


def test_motion_and_filter(dtype):
    world = np.array([[[(-0.75, 0, -2), (-0.25, 0, -2), (-0.5, 1, -2)]]], dtype)
    world = np.repeat(world, 3, axis=0)
    world[:, 0, :, 0] += np.arange(3, dtype=dtype)[:, None]
    result = shadow_depth_pass(world, VIEW, ORTHO, 1, 5, True, 2, 2)
    assert_array_equal(result.valid[:, 0, 0], [[True, False], [False, True], [False, False]])
    assert not result.valid[:, 0, 1].any()
    points = np.tile(np.array([[-0.5, 0.5, -3], [0.5, 0.5, -3], [0, 0, -3], [-0.5, 0.5, -2]], dtype), (3, 1, 1))
    sampled = shadow_filter(points, ORTHO @ VIEW, result.depth, 0, np.ones((3, 4), bool))
    assert_array_equal(sampled.visibility[..., 0], [[0, 1, 0.75, 1], [1, 0, 0.75, 1], [1, 1, 1, 1]])


def test_per_environment_masks_and_transforms(dtype):
    world = np.tile(np.array([face(2), face(3)], dtype), (7, 1, 1, 1))
    views = np.tile(VIEW, (7, 2, 1, 1))
    views[:, 1, 2, 3] = -1
    projections = np.tile(ORTHO, (7, 2, 1, 1))
    projections[2, 0, 2, 3] += 0.25
    valid = np.ones((7, 2), bool)
    valid[1::2, 0] = False
    valid[5] = False
    enabled = np.ones_like(valid)
    enabled[3, 1] = False
    views[4, 0, 0, 0] = np.nan
    world[6, 0, 0, 1] = np.inf
    result = shadow_depth_pass(world, views, projections, 1, 5, valid, 1, 1, light_valid=enabled)
    expected = [[0.25, 0.5], [0.5, 0.75], [0.375, 0.5], [0.5, 1], [1, 0.5], [1, 1], [0.5, 0.75]]
    assert_array_equal(result.depth[..., 0, 0], expected)
    assert_array_equal(result.valid[..., 0, 0], np.array(expected) < 1)


@pytest.mark.parametrize('count', [0, 1])
def test_empty_or_degenerate(dtype, count):
    world = np.zeros((129, count, 3, 3), dtype)
    world[..., 2] = -2
    result = shadow_depth_pass(world, VIEW, ORTHO, 1, 5, True, 2, 3)
    assert result.depth.shape == result.valid.shape == (129, 1, 2, 3)
    assert_array_equal(result.valid, False)
    assert_array_equal(result.depth, 1)


KERNEL_ORTHO = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -.5, -1.5], [0, 0, 0, 1]], np.float32)
KERNEL_PERSPECTIVE = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1.5, -2.5], [0, 0, -1, 0]], np.float32)
CASES = ('before', 'near', 'far', 'beyond', 'edges', 'reverse', 'axial', 'eye', 'tilted', 'overlap',
         'reordered', 'crossing', 'outside', 'negative_w', 'degenerate', 'empty', 'empty_tile', 'nonfinite',
         'tail', 'motion', 'random', 'grouped')


def scene(case):
    height, width = 4, 4
    nenv = {'nonfinite': 9, 'tail': 129, 'motion': 7, 'random': 97, 'grouped': 2049}.get(case, 1)
    nlight = 2 if case in ('overlap', 'reordered', 'nonfinite', 'tail', 'motion', 'random') else 1
    view = np.tile(np.eye(4, dtype=np.float32), (nenv, nlight, 1, 1))
    projection = np.tile(KERNEL_ORTHO, (nenv, nlight, 1, 1))
    near, far = (np.full((nenv, nlight), value, np.float32) for value in (1, 5))
    enabled = np.ones_like(near, bool)
    faces = [face({'before': .5, 'near': 1, 'far': 5, 'beyond': 6}.get(case, 2))]
    if case in ('edges', 'reverse'):
        triangle = [(-.75, .75, -2), (.75, .75, -2), (-.75, -.75, -2)]
        faces = [triangle if case == 'edges' else triangle[::-1]]
    elif case == 'axial':
        height, width = 5, 1
        near[:], far[:] = 2, 3
        faces = [[(-2, -1, 0), (2, -1, 0), (0, 1, -4)]]
    elif case in ('eye', 'tilted'):
        height, width = 9, 11
        projection[:] = KERNEL_PERSPECTIVE
        faces = [[(-1.34, -.88, -2.23), (1.56, -1.21, -3.75), (.18, 1.52, .31 if case == 'eye' else -6.25)]]
    elif case in ('overlap', 'reordered'):
        view[:, 1] = [[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, -6], [0, 0, 0, 1]]
        faces = [face(2), face(3)] if case == 'overlap' else [face(3), face(2)]
    elif case == 'crossing':
        faces = np.array([face(3), face(3)], np.float32)
        faces[0, :, 2] += faces[0, :, 0]
        faces[1, :, 2] -= faces[1, :, 0]
    elif case == 'outside':
        projection[..., 2, 3] += 2
    elif case == 'negative_w':
        projection *= -1
    elif case == 'degenerate':
        faces = [[(0, 0, -2)] * 3]
    elif case == 'empty':
        faces = np.empty((0, 3, 3), np.float32)
    elif case == 'empty_tile':
        height, width = 17, 8
        faces = [[(-1, .25, -2), (1, .25, -2), (0, 1, -2)]]
    elif case == 'grouped':
        height, width = 5, 7
        faces = [face(2), face(3), face(4)]
        view[:, 0, :3, :3] = [[.8, -.6, 0], [.6, .8, 0], [0, 0, 1]]
        projection[:, 0] = KERNEL_PERSPECTIVE
    elif nlight == 2:
        faces = [face(2), face(3)]
        view[:, 1, 2, 3] = -1
    world = np.tile(np.array(faces, np.float32), (nenv, 1, 1, 1))
    valid = np.ones(world.shape[:2], bool)
    if case == 'nonfinite':
        view[1, 0, 3, 1] = np.nan
        projection[2, 1, 2, 2] = np.inf
        far[3, 0] = np.inf
        near[4, 1] = np.nan
        world[5, 0, 0, 1] = np.inf
        world[6, 1, 2, 0] = np.nan
        near[7, 0], near[8, 1] = -1, 5
    elif case == 'tail':
        valid[1::2, 0] = False
        enabled[::3, 1] = False
        valid[4] = False
        projection[-1, 0, 2, 3] += .25
        world[-1, 0, :, 2] = -2.5
    elif case in ('random', 'grouped'):
        rng = np.random.default_rng(127)
        world[..., :2] *= .5
        world += rng.uniform(-.6, .6, world.shape).astype(np.float32)
        view[:, :, :3, 3] = rng.uniform(-.25, .25, (nenv, nlight, 3))
        projection[:, -1] = KERNEL_PERSPECTIVE
        projection[:, -1, 0, 2] = .13
        valid[:] = rng.random(valid.shape) > .2
        enabled[:] = rng.random(enabled.shape) > .1
    return (world, view, projection, near, far, valid, enabled), height, width


def compare(depth, bits, expected):
    assert depth.dtype == expected.depth.dtype == np.float32
    assert_array_equal(bits, expected.valid.astype(np.int32), strict=True)
    target = expected.depth
    assert_array_equal(depth[~expected.valid], target[~expected.valid], strict=True)
    finite = np.isfinite(target)
    assert_array_equal(np.isfinite(depth), finite)
    assert_array_equal(depth[~finite], target[~finite], strict=True)
    difference = np.zeros_like(target, dtype=np.float64)
    difference[finite] = np.abs(depth[finite].astype(np.float64) - target[finite])
    ratio = difference / (1 + np.abs(np.where(finite, target, 0).astype(np.float64)))
    env, light, row, col = np.unravel_index(ratio.argmax(), ratio.shape)
    summary = (f'ratio={ratio.max():.10g} env={env} light={light} row={row} col={col} '
               f'max_abs={difference.max():.10g}')
    assert ratio.max() <= 16 * np.finfo(np.float32).eps, summary
    assert ((depth >= 0) & (depth <= 1)).all()


def check(case, launch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.lighting.shadow_depth_pass.kernel import build

    inputs, height, width = scene(case)
    world, view, projection, near, far, valid, enabled = inputs
    kernel = build(world.shape[1], view.shape[1], height, width, G=4 if case == 'grouped' else 1)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY

    def frame():
        expected = shadow_depth_pass(*inputs[:-1], height, width, light_valid=enabled)
        outputs = []
        for args in kernel.batches(*inputs[:-1], light_valid=enabled):
            result = launch(kernel, args)
            for field in result:
                assert field.shape == (128, kernel.G, view.shape[1] * height * width, 1)
            outputs.append(result)
        batch = 128 * kernel.G
        assert len(outputs) == (len(world) + batch - 1) // batch
        depth, bits = (np.concatenate(parts).reshape(-1, *expected.depth.shape[1:])[:len(world)]
                       for parts in zip(*outputs, strict=True))
        compare(depth, bits, expected)
        return depth, bits

    depth, bits = frame()
    if case in ('before', 'beyond', 'outside', 'negative_w', 'degenerate', 'empty'):
        assert not bits.any()
    elif case in ('near', 'far'):
        assert bits.all()
        assert_array_equal(depth, float(case == 'far'))
    elif case in ('edges', 'reverse'):
        assert_array_equal(bits[0, 0], np.fliplr(np.triu(np.ones((4, 4)))))
    elif case == 'axial':
        assert_array_equal(bits.ravel(), [0, 1, 1, 0, 0])
    elif case in ('eye', 'tilted', 'random', 'grouped'):
        assert bits.any() and not bits.all()
    elif case in ('overlap', 'reordered'):
        assert_array_equal(depth[:, 0], .25)
        assert_array_equal(depth[:, 1], .5)
    elif case == 'crossing':
        assert_array_equal(depth[0, 0, 0], [5/16, 7/16, 7/16, 5/16])
    elif case == 'empty_tile':
        assert bits[..., :8, :].any() and not bits[..., 8:, :].any()
    elif case == 'tail':
        assert_array_equal(depth[-1, 0], .5)
    elif case == 'motion':
        world[0, 0, :, 2] = -4
        view[1, 1, 2, 3] = 0
        projection[2, 0, 2, 3] += .25
        valid[3, 0] = False
        enabled[4, 1] = False
        near[5, 0], far[6, 1] = 2.5, 2
        moved, hits = frame()
        assert_array_equal(moved[:, 0, 0, 0], [.5, .25, .375, .5, .25, .5, .25])
        assert_array_equal(moved[:, 1, 0, 0], [.75, .25, .5, .75, 1, .5, 1])
        assert not hits[[4, 6], 1].any()


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_shadow(case):
    check(case, lambda kernel, args: kernel.simulate_batch(*args))
