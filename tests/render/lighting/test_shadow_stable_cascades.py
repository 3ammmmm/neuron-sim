"""Replay different frames on one NKI build and one allocated trn2 graph, then independent pinhole and light-frame checks for stable cascades.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher
from neuron_sim.render.lighting.shadow_stable_cascades import reference as numpy_ref
from neuron_sim.render.lighting.shadow_stable_cascades import reference as shadow_stable_cascades
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def scene(envs=1):
    return dict(cam_xpos=np.zeros((envs, 2, 3), np.float32),
                cam_xmat=np.tile(np.eye(3, dtype=np.float32), (envs, 2, 1, 1)),
                cam_fovy=[90, 53], aspect=[1, 1.5], light_xdir=[0, 0, -1],
                splits=[[1, 4, 9], [.25, 2, 6]], resolution=[[48, 91], [127, 255]])


def reference_for(data, valid):
    camera = (data.cam_xpos, data.cam_xmat, data.cam_fovy[0], data.aspect[0], data.light_xdir)
    resolution = data.resolution.astype(np.int32)
    if valid.all():
        return numpy_ref.run(*camera, data.splits[0], resolution)
    parts = []
    for level in range(valid.shape[-1]):
        planes = data.splits[0, :, level:level + 2].copy()
        planes[~valid[:, :, level].any(0)] = [1, 2]
        size = resolution[:, :, level:level + 1].clip(min=2)
        parts.append(numpy_ref.run(*camera, planes, size))
    return numpy_ref.StableCascades(*(np.concatenate(values, axis=2) for values in zip(*parts, strict=True)))


def compare(data, result):
    near, far = data.splits[..., :-1], data.splits[..., 1:]
    valid = data.enabled & (near > 0) & (far > near) & np.isfinite(far) & (data.resolution >= 2).all(-1)
    assert result.level.dtype == np.int32 and result.valid.dtype == np.bool_
    assert_array_equal(result.valid, valid)
    assert_array_equal(result.level, np.where(valid, np.arange(valid.shape[-1]), -1))
    reference = reference_for(data, valid)
    errors = {}
    for name in numpy_ref.StableCascades._fields:
        actual = getattr(result, name)
        expected = getattr(reference, name)
        assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
        assert_array_equal(actual[~valid].view(np.uint32), 0)
        expected[~valid] = 0
        if name.endswith('matrix'):
            assert_array_equal(actual[..., 3, :].view(np.uint32), expected[..., 3, :].view(np.uint32))
        delta = np.abs(actual.astype(float) - expected)
        ratio = delta / ((np.abs(expected.astype(float)) + 1) * 16 * np.finfo(np.float32).eps)
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        errors[name] = float(delta.max()), float(ratio.max()), int(worst[0])
        assert ratio.max() <= 1, (name, worst, actual[worst], expected[worst], errors)
    return result


@pytest.fixture(scope='module')
def model():
    from neuron_sim.render.lighting.shadow_stable_cascades import kernel

    return kernel.bind(**scene())[0]


@pytest.fixture(scope='module')
def compiled(model, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.lighting.shadow_stable_cascades import kernel

    program = kernel.build(model)
    folder = tmp_path_factory.mktemp('stable_cascades')
    initial = kernel.bind(**scene())[1]
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(program.function, *next(program.batches(initial)),
                                   artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA']
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(batch):
        for name, value in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for output in outputs:
            output.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True)
        return tuple(np.load(output) for output in outputs)

    def unpack(data, batches):
        fields = []
        for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True):
            target = getattr(data, name)
            for part in parts:
                assert part.shape[:2] == (128, 1)
                assert part.dtype == (np.int32 if target.dtype == bool else target.dtype)
                if target.dtype == bool:
                    assert ((part == 0) | (part == 1)).all()
            fields.append(np.concatenate(parts)[:data.nenv].reshape(target.shape).astype(target.dtype, copy=False))
        return kernel.StableCascades(*fields)

    compare(initial, unpack(initial, [first]))
    return lambda data: unpack(data, [replay(batch) for batch in program.batches(data)])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, model):
    from neuron_sim.render.lighting.shadow_stable_cascades import kernel
    from tests.support import kernel_contract_checks as _testing

    program = kernel.build(model)
    compiled_run = request.getfixturevalue('compiled') if request.param == 'trn2' else None

    def execute(args):
        spec, data = kernel.bind(**args)
        assert spec.sizes == model.sizes and kernel.build(model) is program
        if compiled_run:
            result = compiled_run(data)
        else:
            with _testing.simulator_only():
                state = launcher.run_segment(model, data, kernel.BINDING.segment, device='sim')
            assert launcher.last_run()['execution'] == 'simulator'
            result = kernel.StableCascades(*(getattr(state, name) for name in program.writes))
        return compare(data, result)

    return execute


def test_two_cameras(run):
    args = scene()
    args['cam_xpos'][0, 1] = [2, -1, 3]
    result = run(args)
    assert not np.array_equal(result.light_matrix[0, 0], result.light_matrix[0, 1])
    assert_array_equal(result.level, [[[0, 1], [0, 1]]])


@pytest.mark.parametrize('axis', [0, 1])
def test_translation_crosses_cells(run, axis):
    args = scene(129)
    size = args['resolution'][0][1 - axis]
    grid = np.linspace(-1.2, 1.2, 129)
    args['cam_xpos'][:, 0, axis] = grid * np.sqrt(137) / (size - 1)
    result = run(args)
    shifts = result.light_matrix[:, 0, 0, axis, 3]
    assert_array_equal(np.flatnonzero(np.diff(shifts)), np.flatnonzero(np.diff(np.rint(grid))))
    assert_array_equal(np.rint(-shifts * size / 2), np.rint(grid))


def test_rotation_and_rebinding(run):
    args = scene(7)
    before = run(args)
    angles = np.linspace(0, np.pi, 7, dtype=np.float32)
    rotation = args['cam_xmat'][:, 0]
    rotation[:, 0, 0] = rotation[:, 1, 1] = np.cos(angles)
    rotation[:, 1, 0] = np.sin(angles)
    rotation[:, 0, 1] = -np.sin(angles)
    after = run(args)
    assert_array_equal(before.texel_size, after.texel_size)
    assert_array_equal(before.light_matrix[..., :2, :], after.light_matrix[..., :2, :])
    assert not np.array_equal(before.corners, after.corners)
    args['cam_xpos'][:, 1, 0] += 1
    args['light_xdir'] = [1, -2, 3]
    changed = run(args)
    assert not np.array_equal(changed.light_matrix, after.light_matrix)


def test_variable_light_and_resolution(run):
    args = scene(5)
    args['light_xdir'] = [[0, 1, 0], [0, -1, 0], [1, -2, 3], [1, 10, 0], [0, 0, -2]]
    args['resolution'] = np.arange(2, 42).reshape(5, 2, 2, 2)
    args['cam_fovy'] = [65, 72]
    args['aspect'] = [1.25, .75]
    run(args)


def test_tilt_and_subtexel_motion(run):
    args = scene(5)
    angle = np.linspace(-.7, .7, 5, dtype=np.float32)
    rotation = args['cam_xmat'][:, 1]
    rotation[:, 0, 0] = rotation[:, 2, 2] = np.cos(angle)
    rotation[:, 0, 2] = np.sin(angle)
    rotation[:, 2, 0] = -np.sin(angle)
    before = run(args)
    assert_array_equal(before.texel_size[0], before.texel_size[-1])
    assert not np.array_equal(before.light_matrix[0, 1], before.light_matrix[-1, 1])
    args['cam_xpos'][:, 0, 0] = .45 * before.texel_size[:, 0, 0, 0]
    after = run(args)
    assert_array_equal(before.light_matrix[:, 0, 0, :2], after.light_matrix[:, 0, 0, :2])
    assert not np.array_equal(before.bounds[:, 0], after.bounds[:, 0])


def test_disabled_levels(run):
    args = scene(3)
    args['enabled'] = np.arange(12).reshape(3, 2, 2) % 3 != 0
    args['enabled'][1] = False
    result = run(args)
    assert_array_equal(result.valid, args['enabled'])
    assert_array_equal(result.level[1], -1)


def test_bad_intervals_and_sizes(run):
    args = scene(7)
    args['splits'] = [[1, 1, 3], [.25, 2, np.inf]]
    args['resolution'] = np.full((7, 2, 2, 2), 64)
    args['resolution'][-1, 0, 1, 0] = 1
    result = run(args)
    assert_array_equal(result.valid[0], [[False, True], [True, False]])
    assert not result.valid[-1, 0].any()


def check(actual, expected):
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all()
    ratio = np.max(np.abs(actual.astype(float) - expected) / (1 + np.abs(expected)))
    limit = 16 * np.finfo(actual.dtype).eps
    assert ratio <= limit


def reference(position, rotation, fovy, aspect, direction, splits, resolution):
    eps = np.finfo(position.dtype).eps
    position, rotation, direction = (value.astype(float) for value in (position, rotation, direction))
    rays = []
    for angle, ratio in zip(fovy, aspect, strict=True):
        focal = 1 / np.tan(np.radians(float(angle)) / 2)
        intrinsic = np.diag([focal / ratio, focal, -1])
        screen = [[-1, 1, 1], [1, 1, 1], [1, -1, 1], [-1, -1, 1]]
        rays.append(np.linalg.solve(intrinsic, np.transpose(screen)).T)
    planes = np.stack([splits[:, :-1], splits[:, 1:]], axis=-1).astype(float)
    offsets = planes[..., None, None] * np.array(rays)[:, None, None]
    world = np.einsum('ecij,ckpj->eckpi', rotation, offsets.reshape(*planes.shape[:2], 8, 3))
    world += position[:, :, None, None]

    frames = []
    for ray in direction:
        axis = ray / np.linalg.norm(ray)
        vertical = np.eye(3)[2 if abs(axis[1]) >= 0.99 else 1]
        vertical -= (vertical @ axis) * axis
        vertical /= np.linalg.norm(vertical)
        frames.append([np.cross(axis, vertical), vertical, axis])
    frame = np.array(frames)
    light = np.einsum('eij,eckpj->eckpi', frame, world)
    tight = np.stack([light.min(axis=-2), light.max(axis=-2)], axis=-2)
    center = light.mean(axis=-2)
    radius = np.linalg.norm(light - center[..., None, :], axis=-1).max(axis=-1)
    size = resolution[..., ::-1].astype(float)
    pitch = radius[..., None] * (1 + 4 * eps) / ((size - 1) / 2)
    grid = center[..., :2] / pitch
    cells = np.rint(grid)
    aligned = tight.copy()
    aligned[..., 0, :2] = (cells - size / 2) * pitch
    aligned[..., 1, :2] = (cells + size / 2) * pitch
    return world, light, tight, aligned, pitch, grid, frame


@pytest.mark.parametrize('dtype,envs', [(np.float64, 7), (np.float32, 129)])
def test_independent_projection(dtype, envs):
    rng = np.random.default_rng(94)
    position = rng.uniform(-2, 2, (envs, 2, 3)).astype(dtype)
    rotation = np.linalg.qr(rng.normal(size=(envs, 2, 3, 3)))[0].astype(dtype)
    direction = rng.normal(size=(envs, 3)).astype(dtype)
    direction[:3] = [[0, 4, 0], [1e-8, -2, 1e-7], [0, 0, -3]]
    fovy, aspect = [45, 72], [1.5, 0.75]
    splits = np.array([[0.25, 1, 3, 8], [0.5, 2, 4, 6]], dtype)
    resolution = np.array([[63, 128], [80, 51], [32, 72]])
    args = position, rotation, fovy, aspect, direction, splits, resolution
    result = shadow_stable_cascades.run(*args)
    world, light, tight, aligned, pitch, grid, frame = reference(*args)
    assert all(field.dtype == dtype for field in result)
    check(result.corners, world)
    check(result.bounds, tight)
    check(result.texel_size, pitch)
    threshold = np.floor(grid) + 0.5
    critical = np.abs(grid - threshold) < 16 * np.finfo(dtype).eps * (np.abs(threshold) + 1)
    assert critical.sum() <= grid.size * 0.01
    np.testing.assert_array_equal(np.rint(result.aligned_bounds.mean(axis=-2)[..., :2] / pitch), np.rint(grid))
    guard = 8 * np.finfo(dtype).eps * np.abs(world).sum(axis=-1).max(axis=-1)
    aligned[..., 0, 2] -= guard
    aligned[..., 1, 2] += guard
    check(result.aligned_bounds, aligned)
    assert np.all(result.aligned_bounds[..., 0, :] <= result.bounds[..., 0, :])
    assert np.all(result.aligned_bounds[..., 1, :] >= result.bounds[..., 1, :])

    low, high = aligned[..., 0, :], aligned[..., 1, :]
    clip = np.zeros((*low.shape[:-1], 4, 4))
    clip[..., :3, :3] = 2 * frame[:, None, None] / (high - low)[..., None]
    clip[..., :3, 3] = -(high + low) / (high - low)
    clip[..., 3, 3] = 1
    check(result.light_matrix, clip)
    viewport = np.array([[1, 0, 0, 1], [0, -1, 0, 1], [0, 0, 1, 1], [0, 0, 0, 2]]) / 2
    check(result.sample_matrix, viewport @ clip)
    points = np.concatenate([result.corners, np.ones_like(result.corners[..., :1])], axis=-1)
    ndc = points @ result.light_matrix.swapaxes(-1, -2)
    assert (np.abs(ndc) <= 1).all()
    uvz = points @ result.sample_matrix.swapaxes(-1, -2)
    assert ((uvz >= 0) & (uvz <= 1)).all()
    expected = (light - low[..., None, :]) / (high - low)[..., None, :]
    expected[..., 1] = 1 - expected[..., 1]
    check(uvz[..., :3], expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('axis', [0, 1])
def test_continuous_translation(dtype, axis):
    size = np.array([91, 48])
    pitch = np.sqrt(137) / (size[axis] - 1)
    trajectory = np.linspace(-1.2, 1.2, 129)
    position = np.zeros((129, 1, 3), dtype)
    position[:, 0, axis] = trajectory * pitch
    rotation = np.broadcast_to(np.eye(3, dtype=dtype), (129, 1, 3, 3))
    result = shadow_stable_cascades.run(position, rotation, 90, 1, [0, 0, -1], [1, 4], size[::-1])
    matrix = result.light_matrix[:, 0, 0]
    cells = np.rint(trajectory)
    check(matrix[:, axis, 3], -2 * cells / size[axis])
    np.testing.assert_array_equal(np.flatnonzero(np.diff(matrix[:, axis, 3])), np.flatnonzero(np.diff(cells)))
    np.testing.assert_array_equal(matrix[:, :2, :3], np.broadcast_to(matrix[0, :2, :3], (129, 2, 3)))
    assert np.all(matrix[:, 1 - axis, 3] == 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_tangent_corner_at_half_texel(dtype):
    size = np.arange(2, 2049)
    offset = np.array([4, 4, -1.5])
    radius = np.linalg.norm(offset)
    right = offset / radius
    up = np.array([-1, 1, 0]) / np.sqrt(2)
    rotation = np.array([right, up, np.cross(right, up)], dtype)
    rotation = np.broadcast_to(rotation, (size.size, 1, 3, 3))
    position = rotation[..., 2] * 2.5
    position[:, 0, 0] += radius * (1 + 4 * np.finfo(dtype).eps) / (size - 1)
    resolution = np.stack([size, size], axis=-1)[:, None, None]
    result = shadow_stable_cascades.run(position, rotation, 90, 1, [0, 0, -1], [1, 4], resolution)
    assert np.all(result.bounds[..., 1, 0] <= result.aligned_bounds[..., 1, 0])
    points = np.concatenate([result.corners, np.ones_like(result.corners[..., :1])], axis=-1)
    assert (np.abs(points @ result.light_matrix.swapaxes(-1, -2)) <= 1).all()


def test_rotation_keeps_pitch_and_roll_keeps_grid():
    angle = np.linspace(0, np.pi, 129, dtype=np.float32)
    rotation = np.tile(np.eye(3, dtype=np.float32), (129, 1, 1, 1))
    rotation[:, 0, 0, 0] = rotation[:, 0, 1, 1] = np.cos(angle)
    rotation[:, 0, 0, 1] = -np.sin(angle)
    rotation[:, 0, 1, 0] = np.sin(angle)
    position = np.ones((129, 1, 3), np.float32)
    result = shadow_stable_cascades.run(position, rotation, 53, 2, [1, -2, 3], [1, 3, 9], [127, 255])
    xy = result.light_matrix[..., :2, :]
    np.testing.assert_array_equal(xy, np.broadcast_to(xy[0], xy.shape))
    assert not np.array_equal(result.corners[0], result.corners[32])


@pytest.mark.parametrize('splits', [[], [1], [0, 2], [-1, 2], [1, 1], [1, 4, 3], [1, np.nan], [1, np.inf],
                                    [[1, 2], [2, 3]], [[[1, 2]]]])
def test_invalid_splits(splits):
    with pytest.raises(ValueError):
        shadow_stable_cascades.run(np.zeros((1, 1, 3)), np.eye(3)[None, None], 60, 1, [0, 0, -1], splits, [8, 7])


@pytest.mark.parametrize('direction,size', [([0, 0, 0], [4, 4]), ([0, np.inf, 0], [4, 4]),
                                            ([1, 0, 0], [1, 4]), ([1, 0, 0], [4.5, 5]), ([1, 0, 0], 32)])
def test_invalid_light_or_resolution(direction, size):
    with pytest.raises(ValueError):
        shadow_stable_cascades.run(np.zeros((1, 1, 3)), np.eye(3)[None, None], 60, 1, direction, [1, 2], size)
