"""Independent world-space plane rays and camera-space tile half-spaces.

Then one frame batch that exercises both kernel leaves and 24 positions of each boundary.
"""

import json

import mujoco
import numpy as np
import pytest

from neuron_sim.render.core.raster import reference as raster
from neuron_sim.render.core.raster_clip import reference as kernel_reference
from neuron_sim.render.core.raster_clip import reference as raster_clip
from neuron_sim.render.core.raster_clip.static import make_raster_clip
from neuron_sim.render.core.raster_setup import reference as _raster_setup
from neuron_sim.render.core.raster_setup.static import make_raster_tiles
from neuron_sim.runtime.flags import counter_index
from tests.render.core.test_raster import loaded
from tests.render.core.test_raster_setup import execute
from tests.support import fixtures as testing

CAMERA = '<camera pos="0 0 0" resolution="48 8" fovy="90"/>'
STACK = ''.join(f'<geom type="plane" size="1.5 1.5 .1" pos="0 0 -{depth}"/>' for depth in (2, 4, 8))
SLOPE = ('<geom type="plane" size="3.17 2.7 .1" pos=".11 .03 -3" euler="0 33 0"/>'
         '<geom type="plane" size="6.1 5.1 .1" pos="0 0 -5"/>')


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def scene(dtype, world=STACK, cameras=CAMERA, extent=1, near=1, far=3, nenv=1):
    source = mujoco.MjModel.from_xml_string(
        f'<mujoco><statistic extent="{extent}"/><visual><map znear="{near}" zfar="{far}"/></visual>'
        f'<worldbody>{cameras}{world}</worldbody></mujoco>')
    source, _, model, data = loaded(source, dtype, nenv)
    return source, model, data


def reference(model, data, env, cam, bounds):
    """Intersect rectangles in geom coordinates, without triangles or inverse depth."""
    width, height = model.cam_resolution[cam]
    pitch = 2 * np.tan(np.deg2rad(float(model.cam_fovy[cam])) / 2) / height
    rows, cols = np.indices((height, width))
    local = np.stack(((cols + .5 - width / 2) * pitch, (height / 2 - rows - .5) * pitch,
                      -np.ones_like(rows)), axis=-1)
    camera = data.cam_xmat[env, cam].astype(float)
    origin = data.cam_xpos[env, cam].astype(float)
    rays = local @ camera.T
    best = np.full((height, width), np.inf)
    ids = np.full(best.shape, -1, dtype=np.int32)
    bins = [set() for top in range(0, height, 8) for left in range(0, width, 16)]
    near, far = bounds
    for gid in range(model.ngeom):
        rotation = data.geom_xmat[env, gid].astype(float)
        delta = data.geom_xpos[env, gid].astype(float) - origin
        size = model.geom_size[gid, :2].astype(float)
        start = -delta @ rotation
        direction = rays @ rotation
        axial = np.divide(-start[2], direction[..., 2], out=np.zeros_like(best), where=direction[..., 2] < 0)
        point = start[:2] + axial[..., None] * direction[..., :2]
        covered = np.all(np.abs(point) <= size, axis=-1)
        update = covered & (axial > 0) & (axial >= near) & (axial <= far) & (axial < best)
        ids[update], best[update] = gid, axial[update]

        square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * size
        vertices = (square @ rotation[:, :2].T + delta) @ camera
        for face, indices in enumerate(([0, 1, 2], [0, 2, 3])):
            triangle = vertices[indices]
            depths = -triangle[:, 2]
            if depths.max() < near or depths.min() > far or np.linalg.det(triangle) >= 0:
                continue
            inverse = np.linalg.inv(triangle)
            tile = 0
            for top in range(0, height, 8):
                for left in range(0, width, 16):
                    corners = [[(col - width / 2) * pitch, (height / 2 - row) * pitch, -1]
                               for row in (top, min(top + 8, height)) for col in (left, min(left + 16, width))]
                    weights = corners @ inverse
                    if np.all(weights.max(axis=0) >= 0) and np.any(weights.sum(axis=1) > 0):
                        bins[tile].add(2 * gid + face)
                    tile += 1
    return ids, np.where(ids < 0, -1, best), bins


def verify(model, data, bounds, intervals=None):
    intervals = bounds if intervals is None else intervals
    buckets = raster_clip.bin(model, data, intervals)
    actual = raster_clip.run(model, data, intervals)
    assert actual.raster_depth.dtype == data.dtype
    assert not buckets.overflow.any()
    expected = np.empty(data.raster_depth.shape, dtype=float)
    for env in range(data.nenv):
        for cam in range(model.ncam):
            ids, expected[env, cam], bins = reference(model, data, env, cam, bounds[cam])
            np.testing.assert_array_equal(actual.raster_geomid[env, cam], ids)
            for slots, wanted in zip(buckets.indices[env, cam], bins, strict=True):
                assert sorted(slots[:len(wanted)]) == sorted(wanted)
                assert np.all(slots[len(wanted):] == -1)
    testing.assert_fields({'raster_depth': actual.raster_depth}, {'raster_depth': expected}, 'raster', dtype=data.dtype)
    if data.dtype == np.float32:
        ratio = np.abs(actual.raster_depth - expected) / ((1 + np.abs(expected)) * 16 * np.finfo(np.float32).eps)
        assert ratio.max() <= 1
    miss = expected < 0
    assert np.all(actual.raster_depth[miss] == -1)
    assert not actual.raster_normal[miss].any() and not actual.raster_rgb[miss].any()
    return actual


@pytest.mark.parametrize('near,far,gid', [(1, 3, 0), (5, 9, 2), (2, 2, 0), (3, 4, 1), (8, 10, 2), (5, 7, -1)])
def test_model_bounds(dtype, near, far, gid):
    source, model, data = scene(dtype, near=near, far=far)
    clip = make_raster_clip(source, dtype=dtype)
    assert not clip.flags.writeable and clip.dtype == dtype
    np.testing.assert_array_equal(clip, [[near, far]])
    actual = verify(model, data, [[near, far]], clip)
    assert actual.raster_geomid[0, 0, 4, 24] == gid
    assert raster.run(model, data).raster_geomid[0, 0, 4, 24] == 0


def test_extent_and_camera_order(dtype):
    source, model, data = scene(dtype, cameras=CAMERA * 2, extent=4, near=1.25, far=2.25)
    default = make_raster_clip(source, dtype=dtype)
    np.testing.assert_array_equal(default, [[5, 9], [5, 9]])
    verify(model, data, [[5, 9], [5, 9]], default)
    raw = np.array([[1, 3], [5, 9]])
    clip = make_raster_clip(model, raw)
    raw[:] = 0
    for bounds, table, ids in [([[1, 3], [5, 9]], clip, [0, 2]), ([[5, 9], [1, 3]], clip[::-1], [2, 0])]:
        result = verify(model, data, bounds, table)
        np.testing.assert_array_equal(result.raster_geomid[0, :, 4, 24], ids)


def test_axial_not_range(dtype):
    _, model, data = scene(dtype, '<geom type="plane" size="13 4 .1" pos="0 0 -2"/>')
    result = verify(model, data, [[1.99, 2.01]])
    assert np.all(result.raster_depth == 2)


@pytest.mark.parametrize('near_scan', [True, False])
def test_reference_sweep(dtype, near_scan):
    _, model, data = scene(dtype, SLOPE)
    seen = set()
    for bound in np.linspace(.75, 5.5, 24):
        bounds = [[bound, 6]] if near_scan else [[.5, bound]]
        result = verify(model, data, bounds)
        seen.add(tuple(result.raster_geomid[0, 0, 4]))
    assert len(seen) >= 5


def test_uniform_camera_quaternions(dtype):
    _, model, data = scene(dtype, SLOPE, cameras=CAMERA * 2, nenv=7)
    rng = np.random.default_rng(919)
    rotations = np.empty(data.cam_xmat.shape)
    for rotation in rotations.reshape(-1, 3, 3):
        quat = rng.normal(size=4)
        mujoco.mju_quat2Mat(rotation.ravel(), quat / np.linalg.norm(quat))
    moved = data.replace(cam_xmat=rotations.astype(dtype))
    result = verify(model, moved, [[2.9, 6], [1, 3.3]])
    assert set(np.unique(result.raster_geomid)) == {-1, 0, 1}


def test_empty_scene(dtype):
    _, model, data = scene(dtype, world='')
    verify(model, data, [[1, 3]])


def test_clipped_overflow(dtype):
    plane = '<geom type="plane" size="0 0 .1" pos="0 0 -2"/>'
    _, model, data = scene(dtype, plane * 130 + '<geom type="plane" size="0 0 .1" pos="0 0 -4"/>', cameras=CAMERA * 2)
    bounds = [[1, 3], [3, 5]]
    buckets = raster_clip.bin(model, data, bounds)
    np.testing.assert_array_equal(buckets.overflow[0], [[2] * 3, [0] * 3])
    assert np.all(buckets.indices[0, 1, :, 0] == 130) and np.all(buckets.indices[0, 1, :, 1:] == -1)
    result = raster_clip.run(model, data, bounds)
    assert result.overflow_count[0, counter_index('raster_overflow')] == 6
    assert np.all(result.raster_geomid[0, 0] == 0) and np.all(result.raster_geomid[0, 1] == 130)


def test_replay_after_pixel_clip(dtype):
    front = '<geom type="plane" size="0 0 .1" pos="0 0 -3" euler="0 30 0"/>'
    back = '<geom type="plane" size="0 0 .1" pos="0 0 -5"/>'
    _, model, data = scene(dtype, front * 128 + back)
    bounds = [[3.5, 6]]
    buckets = raster_clip.bin(model, data, bounds)
    assert buckets.overflow[0, 0, 1] == 1
    assert 128 not in buckets.indices[0, 0, 1]
    result = raster_clip.run(model, data, bounds)
    assert result.raster_geomid[0, 0, 4, 24] == 128
    assert result.raster_depth[0, 0, 4, 24] == 5
    assert result.raster_geomid[0, 0, 4, 25] == 0


def test_curved_occluder(dtype):
    spheres = ''.join(f'<geom type="sphere" size=".5" pos="0 0 -{depth}"/>' for depth in (2, 4))
    _, model, data = scene(dtype, spheres, cameras='<camera pos="0 0 0" resolution="9 9"/>')
    result = raster_clip.run(model, data, [[3, 5]])
    assert result.raster_geomid[0, 0, 4, 4] == 1
    assert result.raster_depth[0, 0, 4, 4] == 3.5


def test_invalid_intervals(dtype):
    _, model, _ = scene(dtype)
    for invalid in ([], [1, 3], [[3, 1]], [[-1, 3]], [[1, np.nan]], [[1, np.inf]], [[1, 2], [2, 3]]):
        with pytest.raises(ValueError, match='intervals'):
            make_raster_clip(model, invalid)


SEED = 920
SWEEP = np.linspace(1.05, 4.85, 24)
CENTERS = [0, 2, 0, 1, 2, -1, 1, -1]


def cases():
    bounds = [[1, 3], [5, 9], [2, 2], [4, 4], [8, 8], [5, 7], [2.01, 4], [0, 0]]
    bounds += [[value, 9] for value in SWEEP] + [[0, value] for value in SWEEP] + [[1, 7], [3, 9]] * 4
    _, model, data = scene(np.float32, cameras=CAMERA * len(bounds), nenv=2)
    rotations, positions = data.geom_xmat.copy(), data.geom_xpos.copy()
    angle = np.deg2rad(33.)
    cosine, sine = np.cos(angle), np.sin(angle)
    rotations[1, 0] = [[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]]
    positions[1, 0] = [.11, .03, -2.6]
    cameras = data.cam_xmat.astype(np.float64)
    rng = np.random.default_rng(SEED)
    for frame in cameras:
        for rotation in frame[-8:]:
            quat = rng.normal(size=4)
            mujoco.mju_quat2Mat(rotation.ravel(), quat / np.linalg.norm(quat))
    moved = data.replace(cam_xmat=cameras.astype(np.float32), geom_xmat=rotations, geom_xpos=positions,
                         flags=data.flags | 8, overflow_count=data.overflow_count + 2**24 + 5)
    return model, moved, make_raster_clip(model, bounds)


def check(model, data, bounds, front, image):
    from tests.support import kernel_contract_checks as _testing

    indices, local, overflow, lengths = front
    bins = kernel_reference.bin(model, data, bounds)
    live = bins.indices >= 0
    np.testing.assert_array_equal(indices, bins.indices, strict=True)
    np.testing.assert_array_equal(overflow, bins.overflow, strict=True)
    np.testing.assert_array_equal(lengths, live.sum(axis=-1, dtype=np.int32), strict=True)
    np.testing.assert_array_equal(indices >= 0, live)
    np.testing.assert_array_equal(np.arange(indices.shape[-1]) < lengths[..., None], live)
    coef, _ = _raster_setup.coefficients(_raster_setup.transform(model, data))
    env, cam, tile, slot = np.nonzero(live)
    rows = coef[env, cam, indices[env, cam, tile, slot]]
    origin = make_raster_tiles(model).corners[cam, tile, 0]
    pitch = 2 * np.tan(np.deg2rad(model.cam_fovy[cam]) / 2) / np.float32(data.raster_depth.shape[-2])
    expected = np.stack((rows[..., 0] * pitch[:, None], -rows[..., 1] * pitch[:, None],
                         np.sum(rows * origin[:, None], axis=-1)), axis=-1).reshape(-1, 12)
    want = kernel_reference.run(model, data, bounds)
    for name in ('raster_geomid', 'flags', 'overflow_count'):
        np.testing.assert_array_equal(getattr(image, name), getattr(want, name), strict=True, err_msg=name)
    np.testing.assert_array_equal(image.raster_depth >= 0, want.raster_geomid >= 0)
    assert np.all(image.raster_depth[want.raster_geomid < 0] == -1)
    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    errors = {}
    for name in ('local', 'raster_depth', 'raster_rgb', 'raster_normal'):
        field = 'raster_depth' if name == 'local' else name
        got, target = (local[live], expected) if name == 'local' else (getattr(image, name), getattr(want, name))
        _testing.assert_kernel_fields('raster', '*', {field: got}, {field: target})
        rule = testing._comparison_entry(table, 'raster', '*', field, target)
        delta = np.abs(got.astype(np.float64) - target)
        limit = rule['kernel'] * (np.abs(target.astype(np.float64)) + rule['floor'])
        errors[name] = dict(max_abs=float(delta.max(initial=0)), ratio=float((delta / limit).max(initial=0)))
    return dict(errors=errors, live=int(live.sum()), empty=int((lengths == 0).sum()), indices_diff=0,
                lengths_diff=0, overflow_diff=0, valid_diff=0, geomid_diff=0)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def rendered(request, tmp_path_factory):
    from neuron_sim.render.core.raster_clip import kernel as raster_clip

    model, data, bounds = cases()
    results = []
    for build in (raster_clip.build_setup, raster_clip.build):
        kernel = build(model, bounds)
        assert kernel.sbuf_peak <= 212984
        folder = tmp_path_factory.mktemp(kernel.segment)
        inputs, = kernel.batches(data)
        physical = execute(kernel, inputs, request.param == 'trn2', folder)
        outputs = tuple(value.reshape(data.nenv, model.ncam, *value.shape[2:]) for value in physical)
        results.append(kernel.unpack(data, outputs))
    check(model, data, bounds, *results)
    return model, data, bounds, *results


@pytest.mark.parametrize('cam,expected', list(enumerate(CENTERS)))
def test_center(rendered, cam, expected):
    image = rendered[-1]
    assert image.raster_geomid[0, cam, 4, 24] == expected
    assert image.raster_depth[0, cam, 4, 24] == (2, 4, 8, -1)[expected]


@pytest.mark.parametrize('index', range(len(SWEEP)))
def test_kernel_sweep(rendered, index):
    _, _, bounds, _, image = rendered
    for cam in (8 + index, 32 + index):
        near, far = bounds[cam]
        depth = image.raster_depth[1, cam]
        assert np.all((depth == -1) | ((depth >= near) & (depth <= far)))
        expected = next((geom for geom, value in enumerate((2, 4, 8)) if near <= value <= far), -1)
        assert image.raster_geomid[0, cam, 4, 24] == expected


def test_reveal(rendered):
    _, _, _, front, image = rendered
    ids = image.raster_geomid[1, 8:32]
    assert any(np.any(frame == 0) and np.any(frame == 1) for frame in ids)
    assert np.any((ids[0] == 0) & (ids[12] == 1))
    assert np.any(front[0][1, 20, 1] == 0)
    assert set(np.unique(image.raster_geomid[:, -8:])) >= {-1, 0}


def test_reject_swapped_bounds(rendered):
    model, data, bounds, front, image = rendered
    wrong = bounds.copy()
    wrong[:2] = wrong[1::-1]
    with pytest.raises(AssertionError):
        check(model, data, wrong, front, image)
    with pytest.raises(AssertionError):
        check(model, data, bounds, front, image.replace(raster_geomid=image.raster_geomid[:, ::-1]))


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('count', [1, 129])
def test_frame_tail(compiled, count, tmp_path):
    from neuron_sim.render.core.raster_clip import kernel as raster_clip

    source, model, data = scene(np.float32, nenv=count)
    bounds = make_raster_clip(source, dtype=np.float32)
    positions = data.geom_xpos.copy()
    positions[-1, 0, 2] = -3.5
    data = data.replace(geom_xpos=positions)
    results = []
    for build in (raster_clip.build_setup, raster_clip.build):
        kernel = build(model)
        batches = iter(range((count + 127) // 128))

        def launch(*args, leaf=kernel, sequence=batches):
            return execute(leaf, args, compiled, tmp_path / f'{leaf.segment}-{next(sequence)}')

        results.append(kernel.render(data, launch, bounds))
    check(model, data, bounds, *results)
    assert results[-1].raster_geomid[-1, 0, 4, 24] == -1


@pytest.mark.simulator
def test_nki_overflow():
    from neuron_sim.render.core.raster_clip import kernel as raster_clip

    front = '<geom type="plane" size="0 0 .1" pos="0 0 -3" euler="0 30 0"/>'
    back = '<geom type="plane" size="0 0 .1" pos="0 0 -5"/>'
    _, model, data = scene(np.float32, front * 128 + back)
    bounds = [[3.5, 6]]
    bins = raster_clip.build_setup(model, bounds).simulate(data)
    image = raster_clip.build(model, bounds).simulate(data)
    check(model, data, bounds, bins, image)
    assert bins[2][0, 0, 1] == 1 and 128 not in bins[0][0, 0, 1]
    assert image.raster_geomid[0, 0, 4, 24] == 128
    assert image.raster_geomid[0, 0, 4, 25] == 0


@pytest.mark.simulator
def test_nki_curved():
    from neuron_sim.render.core.raster_clip import kernel as raster_clip

    spheres = ''.join(f'<geom type="sphere" size=".5" pos="0 0 -{depth}"/>' for depth in (2, 4))
    _, model, data = scene(np.float32, spheres, cameras='<camera pos="0 0 0" resolution="9 9"/>')
    image = raster_clip.build(model).simulate(data, [[3, 5]])
    assert image.raster_geomid[0, 0, 4, 4] == 1
    assert image.raster_depth[0, 0, 4, 4] == 3.5
