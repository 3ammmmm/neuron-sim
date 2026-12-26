"""Independent inverse-frustum reference and hand-computed cascade samples.

Compare real NKI execution and replayed trn2 BIR with the reference.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.lighting.cascade_shadow.reference import cascade_projection, cascade_shadow
from neuron_sim.render.lighting.cascade_shadow.reference import cascade_shadow as kernel_reference
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_check(actual, expected, dtype):
    assert actual.dtype == dtype
    testing.assert_fields({'raster_depth': actual}, {'raster_depth': np.asarray(expected, np.float64)},
                          'raster', dtype=dtype)


def reference(position, rotation, fovy, aspect, direction, near, far):
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = position
    focal = 1 / np.tan(np.radians(float(fovy)) / 2)
    perspective = np.array([
        [focal / float(aspect), 0, 0, 0], [0, focal, 0, 0],
        [0, 0, (near + far) / (near - far), 2 * near * far / (near - far)], [0, 0, -1, 0],
    ])
    clip = np.array([[col, row, plane, 1] for plane in (-1, 1)
                     for col, row in [(-1, 1), (1, 1), (1, -1), (-1, -1)]])
    world = pose @ np.linalg.solve(perspective, clip.T)
    world /= world[3]
    axis = direction.astype(float)
    axis /= np.linalg.norm(axis)
    vertical = np.eye(3)[2 if abs(axis[1]) >= 0.99 else 1]
    vertical -= axis * (axis @ vertical)
    vertical /= np.linalg.norm(vertical)
    light = np.eye(4)
    light[:3, :3] = [np.cross(axis, vertical), vertical, axis]
    coords = (light @ world)[:3]
    bounds = np.array([coords.min(1), coords.max(1)])
    translate = np.eye(4)
    translate[:3, 3] = -bounds.mean(0)
    ortho = np.diag([*(2 / np.ptp(coords, axis=1)), 1])
    return world[:3].T, bounds, ortho @ translate @ light


@pytest.mark.parametrize('direction', [(2, -3, 4), (0, 1, 0), (0, -4, 0), (0, 0, -2)])
def test_inverse_frustum_moving_cameras(dtype, direction):
    positions = np.array([[[0, 0, 0], [2, -3, 1]], [[1, 2, 3], [-1, 1, 0]]], dtype)
    angles = np.array([[0, 0.7], [1.2, -0.3]])
    rotations = np.tile(np.eye(3, dtype=dtype), (2, 2, 1, 1))
    rotations[..., 0, 0] = rotations[..., 2, 2] = np.cos(angles)
    rotations[..., 0, 2] = np.sin(angles)
    rotations[..., 2, 0] = -np.sin(angles)
    fovy = np.array([52.3, 87.1], dtype)
    aspect = np.array([1.6, 0.75], dtype)
    lights = np.array([direction, [-2, 1, -1]], dtype)
    splits = np.array([[1, 5, 11], [0.5, 3, 8]], dtype)
    result = cascade_projection(positions, rotations, fovy, aspect, lights, splits, 0.5)
    for env, camera, level in np.ndindex(2, 2, 2):
        near, far = splits[camera, level:level + 2].astype(float)
        expected = reference(positions[env, camera], rotations[env, camera], fovy[camera], aspect[camera],
                             lights[env], near - 0.5 * level, far)
        for actual, target in zip(result, expected, strict=True):
            reference_check(actual[env, camera, level], target, dtype)


def sample(dtype, points, maps, *, splits=(1, 5, 11, 17), overlap=2, valid=None, bias=0, direction=(0, 0, -1)):
    world = np.array(points, dtype)[None, None]
    mask = np.ones(world.shape[:-1], bool) if valid is None else np.array(valid, bool)[None, None]
    result = cascade_shadow(world, mask, np.zeros((1, 1, 3), dtype), np.eye(3, dtype=dtype)[None, None],
                            90, 1, direction, splits, np.array(maps, dtype)[None, None], overlap, bias)
    assert result.cascade.dtype == np.int32
    assert result.weight.dtype == result.visibility.dtype == dtype
    assert result.cascade.shape == result.weight.shape == result.visibility.shape == mask.shape
    return result


def test_near_far_and_internal_splits(dtype):
    distances = [-2, 0, 0.99, 1, 4, 5, 10, 11, 17, 17.01]
    result = sample(dtype, [(0, 0, -depth) for depth in distances], [[[1]], [[1]], [[1]]])
    assert_array_equal(result.cascade[0, 0], [-1, -1, -1, 0, 0, 1, 1, 2, 2, -1])
    assert_array_equal(result.weight[0, 0], [0, 0, 0, 0, 0.5, 0, 0.5, 0, 0, 0])
    assert_array_equal(result.visibility[0, 0], [0, 0, 0, 1, 1, 1, 1, 1, 1, 0])


@pytest.mark.parametrize('level,start', [(0, 3), (1, 9)])
def test_overlap_direction(dtype, level, start):
    points = [(0, 0, -start - step / 2) for step in range(5)]
    result = sample(dtype, points, [[[0]], [[1]], [[0]]])
    assert_array_equal(result.cascade[0, 0], [level] * 4 + [level + 1])
    assert_array_equal(result.weight[0, 0], [0, 0.25, 0.5, 0.75, 0])
    ramp = np.arange(5) / 4
    assert_array_equal(result.visibility[0, 0], ramp if level == 0 else ramp[::-1])


def test_hard_split(dtype):
    result = sample(dtype, [(0, 0, -4.75), (0, 0, -5), (0, 0, -5.25)], [[[0]], [[1]]],
                    splits=[1, 5, 9], overlap=0)
    assert_array_equal(result.cascade[0, 0], [0, 1, 1])
    assert_array_equal(result.weight, 0)
    assert_array_equal(result.visibility[0, 0], [0, 1, 1])


def test_filter_before_blending(dtype):
    maps = [[[1, 0], [0, 0]], [[0, 1], [1, 1]]]
    result = sample(dtype, [(0, 0, -3.5), (0, 0, -4.5)], maps, splits=[1, 5, 11])
    assert_array_equal(result.visibility[0, 0], [0.375, 0.625])


def test_map_edges_and_mask(dtype):
    points = [(-4.5, 4.5, -3), (4.5, -4.5, -3), (5.25, 0, -3), (0, -6, -3), (0, 0, -2), (0, 0, np.nan)]
    result = sample(dtype, points, [[[1, 0, 0], [0, 1, 0]]], splits=[1, 5], overlap=0,
                    valid=[True, True, True, True, False, True])
    assert_array_equal(result.cascade[0, 0], [0, 0, 0, 0, -1, -1])
    assert_array_equal(result.visibility[0, 0], [1, 0, 0, 0, 0, 0])


def test_side_light_inclusive_edges(dtype):
    points = [(0, 0, -5), (0, 0, -3), (0, 0, -1)]
    result = sample(dtype, points, [[[1, 0, 1]]], splits=[1, 5], overlap=0, direction=(1, 0, 0))
    assert_array_equal(result.visibility[0, 0], [1, 0, 1])


def test_partial_off_map(dtype):
    result = sample(dtype, [(6, 0, -3.5), (12, 0, -3.5)], [[[1]], [[1]]], splits=[1, 5, 11])
    assert_array_equal(result.weight, 0.25)
    assert_array_equal(result.visibility[0, 0], [0.25, 0])


def test_oblique_depth_comparison(dtype):
    result = sample(dtype, [(-1, 0, -3), (0, 0, -3), (1, 0, -3)], [[[0.35]]],
                    splits=[1, 5], overlap=0, direction=(1, 0, -1))
    assert_array_equal(result.visibility[0, 0], [1, 1, 0])


def test_bias_at_equality(dtype):
    result = sample(dtype, [(0, 0, -3), (0, 0, -3.5)], [[[0.375]]], splits=[1, 5], overlap=0, bias=0.125)
    assert_array_equal(result.visibility[0, 0], [1, 0])


def test_axial_not_radial_depth(dtype):
    result = sample(dtype, [(3, 3, -4), (-3, -3, -4)], [[[0]], [[1]]], splits=[1, 5, 11])
    assert_array_equal(result.cascade, 0)
    assert_array_equal(result.weight, 0.5)
    assert_array_equal(result.visibility, 0.5)


def test_camera_specific_splits(dtype):
    points = np.array([[[0, 0, -4], [0, 0, -4]]], dtype)
    maps = np.broadcast_to(np.array([0, 1], dtype)[None, None, :, None, None], (1, 2, 2, 1, 1))
    result = cascade_shadow(points, np.ones((1, 2), bool), np.zeros_like(points), np.tile(np.eye(3), (1, 2, 1, 1)),
                            [60, 90], 1, [0, 0, -1], [[1, 5, 9], [1, 3, 7]], maps, overlap=2)
    assert_array_equal(result.cascade, [[0, 1]])
    assert_array_equal(result.weight, [[0.5, 0]])
    assert_array_equal(result.visibility, [[0.5, 1]])


@pytest.mark.parametrize('envs', [1, 7, 129])
def test_view_depth_and_camera_maps(dtype, envs):
    positions = np.zeros((envs, 2, 3), dtype)
    positions[..., 0] = np.arange(envs)[:, None] % 8
    positions[:, 1, 2] = 20
    rotations = np.tile(np.eye(3, dtype=dtype), (envs, 2, 1, 1))
    rotations[:, 1] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
    offsets = np.array([[[0, 0, -2], [0, 0, -6]], [[2, 0, 0], [6, 0, 0]]], dtype)
    points = positions[:, :, None, None, :] + offsets[:, None]
    maps = np.empty((envs, 2, 2, 1, 1), dtype)
    parity = np.arange(envs) % 2
    maps[:, 0, :, 0, 0] = np.stack([parity, 1 - parity], axis=1)
    maps[:, 1, :, 0, 0] = np.stack([1 - parity, parity], axis=1)
    result = cascade_shadow(points, np.ones(points.shape[:-1], bool), positions, rotations, 90, 1,
                            [0, 0, -1], [[1, 5, 9], [1, 3, 7]], maps)
    assert_array_equal(result.cascade, np.broadcast_to([0, 1], (envs, 2, 1, 2)))
    assert_array_equal(result.visibility[:, 0, 0], np.stack([parity, 1 - parity], axis=1))
    assert_array_equal(result.visibility[:, 1, 0], np.stack([1 - parity, parity], axis=1))


@pytest.mark.parametrize('splits,overlap', [([0, 2], 0), ([1, 2, 2], 0), ([1, 3, 5], 3), ([1, 5], -1)])
def test_invalid_slices(dtype, splits, overlap):
    with pytest.raises(ValueError, match='splits|overlap'):
        cascade_projection(np.zeros((1, 1, 3), dtype), np.eye(3)[None, None], 90, 1, [1, 0, 0], splits, overlap)


LIMIT = 16 * np.finfo(np.float32).eps
TILE = 200
SAMPLES = 6 * TILE
CASES = ('boundaries', 'hard', 'ramp', 'full_overlap', 'filter', 'outside', 'bias', 'invalid', 'bad_maps',
         'vertical', 'oblique', 'rotated', 'cameras', 'tail', 'single', 'double')


def scene(case):
    envs = {'cameras': 7, 'tail': 129, 'oblique': 7, 'invalid': 7}.get(case, 1)
    cameras = 2 if case in ('cameras', 'tail', 'rotated') else 1
    levels = {'single': 1, 'double': 2}.get(case, 3)
    position = np.zeros((envs, cameras, 3), np.float32)
    rotation = np.tile(np.eye(3, dtype=np.float32), (envs, cameras, 1, 1))
    light = np.tile(np.array([0, 0, -1], np.float32), (envs, 1))
    fovy, aspect = 90, 1
    splits = np.array([1, 5, 9, 17][:levels + 1], np.float32)
    distances = [.5, 1, 3, 3.5, 4, 4.5, 5, 8, 9, 12, 17, 18]
    offsets = np.zeros((envs, cameras, 12, 3), np.float32)
    offsets[..., 2] = -np.array(distances)
    depth = np.zeros((envs, cameras, levels, 2, 4), np.float32)
    depth[:, :, 1::2] = 1
    valid = np.ones(offsets.shape[:-1], bool)
    overlap, bias = 2, 0
    if case == 'boundaries':
        depth.fill(1)
    elif case == 'hard':
        overlap = 0
    elif case == 'full_overlap':
        overlap = 4
    elif case in ('filter', 'outside', 'single', 'double'):
        depth[..., 0, 1::2] = 1
        depth[..., 1, ::2] = 0
        offsets[..., 0] = np.linspace(-3, 3, 12)
        offsets[..., 1] = np.linspace(2, -2, 12)
        if case == 'outside':
            depth.fill(1)
            offsets[0, 0, 3:6, 0] = [6, 12, -6]
            offsets[0, 0, 7, 1] = 11
        if case == 'single':
            depth = depth[..., :1, :1]
            depth.fill(.5)
    elif case == 'bias':
        depth.fill(.375)
        bias = np.array([.125, -.125, .25], np.float32)
    elif case == 'invalid':
        valid[2, 0, 5:9] = False
        offsets[0, 0, 4, 0] = np.nan
        offsets[1, 0, 5, 2] = np.inf
        offsets[-1, 0, 7, 1] = -np.inf
    elif case == 'bad_maps':
        depth[0, 0, :, 0, 1:3] = [np.nan, np.inf]
        depth[0, 0, 0, 1, 1:3] = [-.1, 1.1]
        bias = [0, 0, np.nan]
    elif case == 'vertical':
        light[:] = [0, -2, 0]
        offsets[..., 1] = np.linspace(-2, 2, 12)
        depth.fill(.5)
    elif case == 'oblique':
        light[:] = [[1, 0, -1], [2, -3, 1], [-1, -2, -4], [0, 1, .01], [1, 9, .5], [1, 2, 3], [0, 0, 2]]
        depth[:] = np.random.default_rng(134).random(depth.shape)
        fovy, aspect = 65, 1.5
    elif cameras == 2:
        splits = [[1, 5, 9, 17], [.5, 3, 7, 12]]
        fovy, aspect = [60, 85], [1.25, .875]
        position[..., 0] = np.arange(envs)[:, None] / 64
        position[:, 1, 2] = 2
        rotation[:, 1] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
        offsets[:, 1] = offsets[:, 1] @ rotation[0, 1].T
        depth[:, 1] = 1 - depth[:, 0]
        light[1::2] = [1, 0, -2]
        if case == 'rotated':
            rotation[:, 0] = [[.8, -.6, 0], [.6, .8, 0], [0, 0, 1]]
        if case == 'tail':
            depth[-1, :, :, 0] = 1 - depth[-1, :, :, 0]
            valid[-1, :, 5] = False
            light[-1] = [1, -2, 0]
    rng = np.random.default_rng(134)
    near, far = np.broadcast_to(splits, (cameras, levels + 1))[:, [0, -1]].T
    rays = rng.uniform(-1, 1, (envs, cameras, SAMPLES - 12, 3)).astype(np.float32)
    rays[..., 2] = -1
    rays[..., :2] *= np.tan(np.deg2rad(np.broadcast_to(fovy, cameras)) / 2)[:, None, None]
    rays[..., 0] *= np.broadcast_to(aspect, cameras)[:, None]
    rays *= rng.uniform(near[:, None, None], far[:, None, None], rays[..., :1].shape)
    offsets = np.concatenate((offsets, rays @ rotation.swapaxes(-1, -2)), axis=2)
    valid = np.pad(valid, ((0, 0), (0, 0), (0, SAMPLES - 12)), constant_values=True)
    points = position[:, :, None] + offsets
    if cameras == 2:
        valid = valid.reshape(envs, cameras, -1, 4)
        points = points.reshape(*valid.shape, 3)
    return points, valid, position, rotation, fovy, aspect, light, splits, depth, overlap, bias


def close_to(value, threshold):
    return np.abs(value - threshold) < LIMIT * (1 + np.abs(threshold))


def taps_at(xyz, depth, bias, env, cam, level):
    height, width = depth.shape[-2:]
    col = (1 + xyz[..., 0]) * (width / 2) - .5
    row = (1 - xyz[..., 1]) * (height / 2) - .5
    left, top = np.floor(col).astype(int), np.floor(row).astype(int)
    rows = (top[..., None] + [0, 0, 1, 1]).clip(0, height - 1)
    cols = (left[..., None] + [0, 1, 0, 1]).clip(0, width - 1)
    stored = depth[env[..., None], cam[..., None], level, rows, cols]
    receiver = (1 + xyz[..., 2]) * .5 - bias[env, cam, level]
    good = (stored >= 0) & (stored <= 1)
    near = good & close_to(receiver[..., None], stored)
    return near, stored, receiver, good, col - left, row - top


def filter_choices(near, stored, receiver, good, dx, dy):
    choices = set()
    for cutoff in [receiver, *stored[near]]:
        for passed in (stored >= cutoff, stored > cutoff):
            taps = good & np.where(near, passed, stored >= receiver)
            lines = (1 - dx) * taps[::2] + dx * taps[1::2]
            choices.add((1 - dy) * lines[0] + dy * lines[1])
    return choices


def check_thresholds(args, expected, result):
    points, valid, position, rotation, _, _, _, splits, depth, overlap, bias = args
    envs, cameras, levels = depth.shape[:3]
    points = points.reshape(envs, cameras, -1, 3)
    valid = valid.reshape(points.shape[:-1])
    edges = np.broadcast_to(np.asarray(splits, np.float32), (cameras, levels + 1))
    bias = np.broadcast_to(np.asarray(bias, np.float32), depth.shape[:3])
    with np.errstate(invalid='ignore'):
        view = -np.sum((points - position[:, :, None]) * rotation[:, :, None, :, 2], axis=-1)
        world = np.concatenate((points, np.ones_like(view[..., None])), axis=-1)
        clip = np.einsum('ecnj,eckij->ecnki', world, expected.projection.light_matrix)[..., :3]
    split = close_to(view[..., None], edges[:, None, :]) & valid[..., None]
    mask = split.any(axis=-1)
    index = expected.cascade.reshape(view.shape)
    weight = expected.weight.reshape(view.shape)
    actual = [field.reshape(view.shape) for field in result[1:]]
    for level in range(levels):
        active = (index == level) | ((index == level - 1) & (weight > 0))
        xyz = clip[..., level, :]
        active &= np.isfinite(bias[..., level, None]) & np.isfinite(xyz).all(axis=-1)
        extent = np.abs(xyz).max(axis=-1)
        mask |= active & close_to(extent, 1)
        env, cam, point = np.nonzero(active & (extent <= 1))
        near = taps_at(xyz[env, cam, point], depth, bias, env, cam, level)[0]
        mask[env, cam, point] |= near.any(axis=-1)

    assert mask.sum() * 100 <= mask.size
    for where in zip(*np.nonzero(mask), strict=True):
        env, cam, point = where
        selected, fraction, visibility = (field[where] for field in actual)
        allowed = {index[where]}
        for edge in np.flatnonzero(split[where]):
            allowed.update((edge - 1, edge if edge < levels else -1))
        assert selected in allowed, (where, selected, allowed)
        if selected == -1:
            assert fraction == visibility == 0
            continue
        ramp = 0.
        if overlap and selected + 1 < levels:
            ramp = np.clip((view[where] - (edges[cam, selected + 1] - overlap)) / overlap, 0, 1)
        assert 0 <= fraction <= 1 and abs(fraction - ramp) <= LIMIT * (1 + ramp), where
        if ramp == 0:
            assert fraction == 0, where
        choices = {0.}
        for level, factor in ((selected, 1 - ramp), (selected + 1, ramp)):
            if not factor:
                continue
            xyz = clip[env, cam, point, level]
            extent = np.max(np.abs(xyz))
            offset = bias[env, cam, level]
            if not np.isfinite(offset) or (extent > 1 and not close_to(extent, 1)):
                continue
            samples = filter_choices(*taps_at(xyz.clip(-1, 1), depth, bias, env, cam, level))
            if close_to(extent, 1):
                samples.add(0.)
            choices = {base + factor * sample for base in choices for sample in samples}
        assert 0 <= visibility <= 1 and any(abs(visibility - value) <= LIMIT * (1 + value)
                                            for value in choices), (where, visibility, choices)
    return mask.reshape(args[1].shape)


def kernel_check(case, args, result):
    from neuron_sim.render.lighting.cascade_shadow import kernel as shadow

    expected = kernel_reference(*args)
    threshold = check_thresholds(args, expected, result)
    worst = (0., '', ())
    for name, actual, target in zip(shadow.BINDING.writes, (*result.projection, *result[1:]),
                                    (*expected.projection, *expected[1:]), strict=True):
        assert actual.shape == target.shape and actual.dtype == target.dtype
        if name == 'cascade':
            np.testing.assert_array_equal(actual[~threshold], target[~threshold])
            continue
        for predicate in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(predicate(actual), predicate(target))
        finite = np.isfinite(target)
        if name in ('visibility', 'weight'):
            finite &= ~threshold
        error = np.zeros_like(target, dtype=np.float64)
        values = target[finite].astype(np.float64)
        error[finite] = np.abs(actual[finite] - values) / (1 + np.abs(values))
        location = tuple(map(int, np.unravel_index(error.argmax(), error.shape)))
        worst = max(worst, (float(error[location]), name, location))
    assert worst[0] <= LIMIT, worst
    outside = result.cascade == -1
    np.testing.assert_array_equal(result.visibility[outside], 0)
    np.testing.assert_array_equal(result.weight[outside | ((expected.weight == 0) & ~threshold)], 0)
    np.testing.assert_array_equal(result.projection.light_matrix[..., 3, :],
                                  expected.projection.light_matrix[..., 3, :])
    if case in ('cameras', 'tail'):
        assert threshold[4, 1, 2, 1]
    if case == 'ramp':
        np.testing.assert_array_equal(expected.visibility[0, 0, :12], [0, 1, 0, .25, .5, .75, 1, .5, 0, 0, 0, 0])
        stable = ~threshold[0, 0, :12]
        np.testing.assert_array_equal(result.visibility[0, 0, :12][stable], expected.visibility[0, 0, :12][stable])
    elif case == 'outside':
        np.testing.assert_array_equal(result.visibility[0, 0, 3:6], [.25, 0, .75])
    elif case == 'boundaries':
        np.testing.assert_array_equal(expected.cascade[0, 0, :12], [-1, 0, 0, 0, 0, 0, 1, 1, 2, 2, 2, -1])
    elif case == 'tail':
        for index in (0, 127):
            assert not np.array_equal(result.visibility[index, :, :3], result.visibility[128, :, :3])


def tiles(args):
    points, valid, *params = args
    shape = (*valid.shape[:2], -1, TILE)
    for block in range(SAMPLES // TILE):
        yield points.reshape(*shape, 3)[:, :, block], valid.reshape(shape)[:, :, block], *params


def exercise(case, run):
    from neuron_sim.render.lighting.cascade_shadow import kernel as shadow

    args = scene(case)
    results = [shadow.unpack(run(*shadow.bind(*tile)), tile[1].shape) for tile in tiles(args)]
    for result in results[1:]:
        for field, first in zip(result.projection, results[0].projection, strict=True):
            np.testing.assert_array_equal(field, first)
    fields = [np.concatenate(parts, axis=2).reshape(args[1].shape)
              for parts in zip(*(result[1:] for result in results), strict=True)]
    kernel_check(case, args, shadow.CascadeShadow(results[0].projection, *fields))


@pytest.fixture(scope='module')
def built():
    from neuron_sim.render.lighting.cascade_shadow import kernel as shadow

    specs = (shadow.bind(*next(tiles(scene(case))))[0] for case in ('ramp', 'single', 'double'))
    return {spec: shadow.build(spec) for spec in specs}


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_level1(case, built):
    exercise(case, lambda spec, data: built[spec].simulate(data))


@pytest.fixture(scope='module')
def compiled(tmp_path_factory, built):
    from nki import _config

    compiler = compiled_support.namespace()
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    programs = {}

    def run(spec, data):
        kernel = built[spec]
        batches = []
        for inputs in kernel.batches(data):
            if spec not in programs:
                folder = tmp_path_factory.mktemp('cascade')
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                    neff, outputs = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                                            simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
                assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
                assert compiler['instruction_counts'](folder)['GATHER'] == 4 * spec.levels
                resources(folder)
                program, = (folder / 'sg00').glob('bir_debug.*after-hbm_usage*.json')
                programs[spec] = program
            else:
                program = programs[spec]
                work = program.parent
                for name, value in zip(kernel.reads, inputs, strict=True):
                    np.save(work / f'{name}.npy', value)
                paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]
                for path in paths:
                    path.unlink()
                subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                                '--enable-check-outputs=false', f'--program-dir={work.parent}',
                                f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True)
                outputs = tuple(np.load(path) for path in paths)
            batches.append(outputs)
        assert len(batches) == (data.nenv + 127) // 128
        fields = {}
        for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
            fields[name] = np.concatenate(parts)[:data.nenv].reshape(getattr(data, name).shape)
        return data.replace(**fields)

    return run


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_level2(case, compiled):
    exercise(case, compiled)
