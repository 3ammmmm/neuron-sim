"""Physical NKI and scheduled trn2 cube-shadow outputs, including padded lanes, then scalar cube-plane intersections and exact shadow fractions.
"""

import subprocess
from importlib.util import find_spec
from itertools import product
from math import floor
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.lighting.point_shadow.reference import point_shadow
from neuron_sim.render.lighting.point_shadow.reference import point_shadow as reference
from tests.support import compiled
from tests.support.chip_probe import resources


def _compile(kernel, inputs, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, outputs = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert report['instructions']['DMA'] == kernel.instructions['DMA'] == 17
    assert compiler['instruction_counts'](folder)['GATHER'] > 0
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(batch):
        for name, value in zip(kernel.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return outputs, replay


def _check(name, actual, expected, projected, indices):
    if expected.dtype.kind != 'f':
        np.testing.assert_array_equal(actual, expected.astype(np.int32), strict=True, err_msg=name)
        return
    assert actual.dtype == expected.dtype == np.float32
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    np.testing.assert_array_equal(actual[~finite], expected[~finite])
    np.testing.assert_array_equal(actual[~projected], expected[~projected])
    if name == 'visibility':
        fixed = (expected == 0) | (expected == 1)
        np.testing.assert_array_equal(actual[fixed], expected[fixed])
    ratio = np.zeros_like(expected, np.float64)
    target = expected[finite].astype(np.float64)
    ratio[finite] = np.abs(actual[finite] - target) / (1 + np.abs(target))
    worst = np.unravel_index(ratio.argmax(), ratio.shape)
    summary = f'{name} ratio={ratio[worst]:.10g} env={indices[worst[0]]} index={worst[1:]}'
    assert ratio.max() <= 16 * np.finfo(np.float32).eps, summary


@pytest.fixture(scope='module', params=[pytest.param('level1', marks=pytest.mark.simulator),
                                        pytest.param('level2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.lighting.point_shadow import kernel as point_shadow

    kernels, programs = {}, {}

    def frame(*, replace_padding=False, **args):
        spec, data = point_shadow.bind(**args)
        if spec not in kernels:
            kernels[spec] = point_shadow.build(spec)
        kernel = kernels[spec]
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        expected = reference(**args)
        chunks = []
        for batch, inputs in enumerate(kernel.batches(data)):
            indices = np.arange(128) + batch * 128
            padding = indices >= data.nenv
            indices[indices >= data.nenv] = 0
            if replace_padding and padding.any():
                indices[padding] = 1
                for name, tile in zip(kernel.reads, inputs, strict=True):
                    tile[padding] = getattr(data, name)[1].reshape(tile.shape[1:])
            if request.param == 'level1':
                outputs = kernel.simulate_batch(*inputs)
            elif spec in programs:
                outputs = programs[spec](inputs)
            else:
                outputs, programs[spec] = _compile(kernel, inputs, tmp_path_factory.mktemp('point_shadow'))
            values = []
            for name, physical, target in zip(kernel.writes, outputs, expected, strict=True):
                assert physical.shape == (128, 1, spec.samples * spec.lights, target[0].size // data.face[0].size)
                actual = physical.reshape(128, *target.shape[1:])
                _check(name, actual, target[indices], expected.projected[indices], indices)
                values.append(actual)
            chunks.append(values)
        assert len(chunks) == (data.nenv + 127) // 128
        return point_shadow.PointShadow(*(np.concatenate(parts)[:data.nenv] for parts in zip(*chunks, strict=True)))

    return frame


def scene(envs=1, size=4):
    return dict(pnt=np.zeros((envs, 12, 3), np.float32), light_xpos=np.zeros((envs, 2, 3), np.float32),
                light_xmat=np.stack([np.eye(3, dtype=np.float32)] * 2),
                depth=np.zeros((envs, 2, 6, size, size), np.float32), near=1, far=8, bias=0,
                valid=np.ones((envs, 12), bool), light_valid=np.ones((envs, 2), bool))


@pytest.mark.parametrize('size', [1, 4, 7])
@pytest.mark.parametrize('face', range(6))
def test_faces_edges_corners(run, face, size):
    args = scene(size=size)
    offsets = [(0, 0), (.625, -.125), (-1, .25), (1, -.25), (.5, -1), (-.5, 1),
               (-.9375, -.25), (.125, .9375), (-1, -1), (1, -1), (-1, 1), (1, 1)]
    local = np.array([direction_at(face, *offset) for offset in offsets], np.float32) * 4
    args['light_xmat'][0] = [[0, -1, 0], [0, 0, 1], [-1, 0, 0]]
    args['light_xpos'][0, 0] = [3, -4, 5]
    args['pnt'][0] = local @ args['light_xmat'][0].T + args['light_xpos'][0, 0]
    maps = args['depth']
    maps[:] = (np.arange(maps.size).reshape(maps.shape) * 5 % 9) / 8
    result = run(**args)
    assert result.face[0, 0, 0] == face
    np.testing.assert_array_equal(result.uv[0, 0, 0], [.5, .5])
    assert np.any(result.texel_face[0, 2:, 0] != result.face[0, 2:, 0, None])


@pytest.mark.parametrize(('stored', 'axial'), [(0, 1), (.625, 2), (.9375, 4), (1, 5)])
def test_depth_threshold(run, stored, axial):
    args = scene()
    args.update(far=5, bias=[0, .25])
    args['depth'].fill(stored)
    args['pnt'][0, :3] = [[axial, axial / 2, 0], [axial + .25, 0, 0], [axial + .5, 0, 0]]
    result = run(**args)
    np.testing.assert_array_equal(result.visibility[0, :3], [[1, 1], [0, axial < 5], [0, 0]])


def test_bad_taps_and_invalid_directions(run):
    args = scene(7)
    args['pnt'][:] = [[2, 0, 0], [-2, 0, 0], [0, 0, 0], [.75, .75, .75], [0, -9, 0], [np.nan, 1, 0],
                      [1, 0, np.inf], [0, 0, -1], [8, -8, 8], [0, 2, 0], [0, 2, 2], [2, 0, 2]]
    args['depth'][:, :, 0, 1:3, 1:3] = [[np.nan, 1], [-1, np.inf]]
    args['valid'][:, -1] = False
    args['light_valid'][1, 0] = False
    args['light_xmat'] = np.broadcast_to(args['light_xmat'], (7, 2, 3, 3)).copy()
    args['light_xmat'][2, 1, 1, 2] = np.inf
    args['light_xpos'][3, 1, 0] = np.nan
    args.update(near=np.array([1, 0, 1, 1, 1, 1, 1])[:, None], far=np.array([8, 8, 8, 8, 1, np.inf, 8])[:, None],
                bias=np.array([0, 0, 0, 0, 0, 0, np.nan])[:, None])
    result = run(**args)
    np.testing.assert_array_equal(result.passed[0, 0, 0], [0, 1, 0, 0])
    assert result.visibility[0, 0, 0] == .25
    np.testing.assert_array_equal(result.face[0, :, 0], [0, 1, -1, -1, -1, -1, -1, 5, 0, 2, 2, -1])


@pytest.mark.parametrize('envs', [1, 7, 129])
def test_dynamic_frames(run, envs):
    args = scene(envs)
    rng = np.random.default_rng(132 + envs)
    args['pnt'][:] = rng.uniform(-5, 5, args['pnt'].shape)
    args['light_xpos'][:] = rng.uniform(-1, 1, args['light_xpos'].shape)
    args['light_xmat'][1] = [[.6, -.8, 0], [.8, .6, 0], [0, 0, 1]]
    args['depth'][:] = rng.random(args['depth'].shape, dtype=np.float32)
    args['valid'] = args['valid'].reshape(envs, 3, 4)
    args['pnt'] = args['pnt'].reshape(envs, 3, 4, 3)
    args['light_valid'][:, 1] = np.arange(envs) % 3 != 1
    before = run(**args)
    args['depth'][-1, 0].fill(1)
    after = run(**args)
    np.testing.assert_array_equal(before.visibility[:-1], after.visibility[:-1])
    np.testing.assert_array_equal(before.visibility[..., 1], after.visibility[..., 1])
    assert np.any(before.visibility[-1, ..., 0] != after.visibility[-1, ..., 0])
    args['light_xpos'][:, 0, 0] += 2
    args['light_xmat'][1] = np.eye(3)
    args['pnt'][:, 0, 0] = [1, -3, 1]
    args['light_valid'][:, 1] ^= True
    args.update(near=[.5, 1], far=[6, 9], bias=[.25, -.125])
    moved = run(**args)
    assert np.any(after.face != moved.face)


def test_shared_maps_and_single_point(run):
    args = scene(129)
    args['depth'] = args['depth'][0]
    args['depth'][1].fill(1)
    args['light_xpos'] = args['light_xpos'][0]
    args['pnt'] = np.full((129, 3), [4, 4, 0], np.float32)
    args['valid'] = np.arange(129) != 127
    args['light_valid'] = True
    result = run(**args)
    np.testing.assert_array_equal(result.visibility[-2:], [[0, 0], [0, 1]])


@pytest.mark.parametrize('lights', [1, 3])
def test_alternate_padding(run, lights):
    envs = 129
    args = dict(pnt=np.full((envs, 3), [2, 1, 0], np.float32), light_xpos=np.zeros((lights, 3)),
                light_xmat=np.stack([np.eye(3)] * lights), depth=np.zeros((envs, lights, 6, 2, 2), np.float32),
                near=1, far=8, bias=0, valid=np.ones(envs, bool))
    args['pnt'][1] = [0, 0, -4]
    args['depth'][1].fill(1)
    args['pnt'][-1] = [0, 4, 4]
    args['depth'][-1, ::2].fill(1)
    original = run(**args)
    changed = run(replace_padding=True, **args)
    for before, after in zip(original, changed, strict=True):
        np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(original.visibility[-1], np.arange(lights) % 2 == 0)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def project(direction):
    east, north, front = direction
    distances = (east, -east, north, -north, front, -front)
    scale = max(distances)
    face = distances.index(scale)
    right = (-front, front, east, east, east, -east)[face]
    down = (-north, -north, front, -front, -north, -north)[face]
    return face, (scale + right) / (2 * scale), (scale + down) / (2 * scale), scale


def direction_at(face, right, down):
    return ((1, -down, -right), (-1, -down, right), (right, 1, down),
            (right, -1, -down), (right, -down, 1), (-right, -down, -1))[face]


def check_projection(result, index, direction, cube):
    face, horizontal, vertical, scale = project(direction)
    assert result.projected[index]
    assert result.face[index] == face
    assert_array_equal(result.uv[index], [horizontal, vertical])
    assert result.compare_depth[index] == scale
    size = cube.shape[-1]
    col, row = horizontal * size - 0.5, vertical * size - 0.5
    visibility = 0
    for tap, (row_step, col_step) in enumerate(product(range(2), repeat=2)):
        top, left = floor(row) + row_step, floor(col) + col_step
        ray = direction_at(face, (2 * left + 1) / size - 1, (2 * top + 1) / size - 1)
        neighbor, across, along, _ = project(ray)
        target = min(size - 1, floor(along * size)), min(size - 1, floor(across * size))
        assert result.texel_face[index][tap] == neighbor
        assert_array_equal(result.texel_rc[index][tap], target)
        stored = float(cube[neighbor][target])
        passed = stored >= 8 * (scale - 1) / (7 * scale)
        assert result.passed[index][tap] == passed
        visibility += passed * (1 - abs(top - row)) * (1 - abs(left - col))
    assert result.visibility[index] == visibility


def query(dtype, points, cube, bias=0, **kwargs):
    result = point_shadow(np.array([points], dtype), np.zeros((1, 3)), np.eye(3)[None], cube[None],
                          1, 8, bias, np.ones((1, len(points)), bool), **kwargs)
    assert result.uv.dtype == result.compare_depth.dtype == result.visibility.dtype == dtype
    assert result.projected.dtype == result.passed.dtype == np.bool_
    assert result.face.dtype.kind == result.texel_face.dtype.kind == result.texel_rc.dtype.kind == 'i'
    return result


@pytest.mark.parametrize('face', range(6))
@pytest.mark.parametrize('size', [1, 4, 7])
def test_rotated_faces_and_seams(dtype, face, size):
    rotation = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype)
    position = np.array([3, -4, 5], dtype)
    offsets = [(0, 0), (-0.25, 0.5), (0.625, -0.125)]
    for sign in (-1, 1):
        offsets.extend([(sign, 0.25), (-0.5, sign), (sign * 0.9375, -0.25), (0.125, sign * 0.9375)])
    offsets.extend(product((-1, 1), repeat=2))
    local = np.array([direction_at(face, *offset) for offset in offsets], dtype) * 4
    points = local @ rotation.T + position
    cube = (np.arange(6 * size**2).reshape(6, size, size) * 5 % 9).astype(dtype) / 8
    result = point_shadow(points[None], position[None], rotation[None], cube[None], 1, 8, 0,
                          np.ones((1, len(points)), bool))
    for sample, direction in enumerate(local.tolist()):
        check_projection(result, (0, sample, 0), direction, cube)


@pytest.mark.parametrize(('stored', 'axial'), [(0, 1), (0.625, 2), (0.9375, 4), (1, 5)])
def test_perspective_depth_and_bias(dtype, stored, axial):
    points = np.array([[[axial, axial / 2, 0], [axial + 0.25, 0, 0], [axial + 0.5, 0, 0]]], dtype)
    result = point_shadow(points, np.zeros((2, 3)), np.stack([np.eye(3)] * 2),
                          np.full((2, 6, 2, 2), stored, dtype), 1, 5, [0, 0.25], np.ones((1, 3), bool))
    expected = [[1, 1], [0, axial < 5], [0, 0]]
    assert_array_equal(result.visibility[0], expected)
    assert_array_equal(result.passed[0], np.repeat(np.array(expected)[..., None], 4, axis=-1))
    assert_array_equal(result.compare_depth[0, 0], [axial, axial - 0.25])


def test_clip_and_zero_direction(dtype):
    points = [(0, 0, 0), (0.75, 0.75, 0.75), (0, -9, 0), (np.nan, 1, 0), (1, 0, np.inf),
              (0, 0, -1), (8, -8, 8)]
    with np.errstate(all='raise'):
        result = query(dtype, points, np.ones((6, 2, 2), dtype))
    assert_array_equal(result.projected[0, :, 0], [0, 0, 0, 0, 0, 1, 1])
    assert_array_equal(result.visibility, result.projected)
    assert_array_equal(result.face[0, :, 0], [-1, -1, -1, -1, -1, 5, 0])
    for field in (result.texel_face, result.texel_rc):
        assert_array_equal(field[~result.projected], -1)
    for field in (result.uv, result.compare_depth, result.passed):
        assert_array_equal(field[~result.projected], 0)


def test_compare_before_filter(dtype):
    cube = np.zeros((6, 2, 2), dtype)
    cube[0] = [[np.nan, 1], [-1, np.inf]]
    cube[1] = [[0, 1], [0, 0]]
    result = query(dtype, [(2, 0, 0), (-2, 0, 0)], cube)
    assert_array_equal(result.passed[0, :, 0], [[0, 1, 0, 0]] * 2)
    assert_array_equal(result.visibility, 0.25)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_environment_light_isolation(dtype, nenv):
    env = np.arange(nenv)
    pos = np.zeros((nenv, 3, 3), dtype)
    pos[..., 0] = env[:, None]
    pos[:, 1, 0] += 8
    points = np.broadcast_to(pos[:, :1, None] + np.array([4, 4, 0], dtype), (nenv, 2, 1, 3))
    valid = np.ones(points.shape[:-1], bool)
    valid[:, 1] = False
    active = np.ones((nenv, 3), bool)
    active[:, 2] = False
    maps = np.zeros((nenv, 3, 6, 4, 4), dtype)
    maps[:, 0, 0] = (env % 2)[:, None, None]
    maps[:, 1, 1] = (env % 3 == 0)[:, None, None]
    maps[:, 1, 2] = 1
    for _ in range(2):
        result = point_shadow(points, pos, np.stack([np.eye(3)] * 3), maps, 1, 8, 0, valid, light_valid=active)
        assert_array_equal(result.projected, valid[..., None] & active[:, None, None, :])
        assert_array_equal(result.visibility[~result.projected], 0)
        for batch, light in product(range(nenv), range(2)):
            check_projection(result, (batch, 0, 0, light), (4 - 8 * light, 4, 0), maps[batch, light])
        np.subtract(1, maps, out=maps)


def test_invalid_light_parameters(dtype):
    result = point_shadow(np.array([[0, 2, 0]], dtype), np.zeros((5, 3)), np.stack([np.eye(3)] * 5),
                          np.ones((5, 6, 1, 1)), [0, 2, 1, 1, 1], [4, 2, np.inf, 4, 4],
                          [0, 0, 0, np.nan, 0], np.ones(1, bool))
    assert_array_equal(result.projected, [[0, 0, 0, 0, 1]])
    assert_array_equal(result.visibility, result.projected)
