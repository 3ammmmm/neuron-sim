"""Analytic planes and independent light-ray sampling for receiver shadows.

Check the same runtime frames in NKI and the allocated trn2 program.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.lighting.shadow_depth_pass.reference import shadow_depth_pass
from neuron_sim.render.lighting.shadow_receiver.reference import build_shadow_receiver, shadow_receiver
from neuron_sim.render.lighting.shadow_receiver import reference as numpy_ref
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_check(result, dtype, depth, bias, visibility, projected=True):
    assert result.projected.dtype == np.bool_
    assert_array_equal(result.projected, projected)
    for actual, expected in zip(result[:3], (depth, bias, visibility), strict=True):
        assert actual.dtype == dtype and actual.shape == result.projected.shape
        expected = np.asarray(expected, np.float64)
        bound = 16 * np.finfo(dtype).eps * (1 + np.abs(expected))
        ratio = np.abs(actual.astype(np.float64) - expected) / bound
        assert np.all(ratio <= 1)
        fixed = np.broadcast_to((expected == 0) | (expected == 1), actual.shape)
        assert_array_equal(actual[fixed], np.broadcast_to(expected, actual.shape)[fixed])


@pytest.mark.parametrize('depth_scale', [0.25, 1, 2])
def test_orthographic_plane(dtype, depth_scale):
    normals = np.array([[[0, 0, -4], [2, 0, -1], [1, -2, -2], [1, 0, -1e-8], [0, 1, 0]]], dtype)
    matrix = np.diag([2, 1, depth_scale, 1])[None]
    result = shadow_receiver(np.zeros_like(normals), normals, matrix, np.full((1, 4, 8), 0.4375),
                             np.ones((1, 5), bool), bias=1/64, slope_scale=0.5, max_bias=0.25)
    slopes = np.array([0, depth_scale / 8, depth_scale / 4, np.inf, np.inf])
    bias = np.minimum(0.25, 1/64 + slopes / 2)[None, :, None]
    reference_check(result, dtype, 0.5, bias, bias >= 1/16)


@pytest.mark.parametrize('enabled', [False, True])
def test_plane_depth_map(dtype, enabled):
    vertices = np.array([[[-4, -4, -3], [4, -4, -1], [0, 4, -2]]], dtype)
    projection = np.eye(4, dtype=dtype)[None]
    projection[0, 2] = [0, 0, -0.5, -1]
    maps = shadow_depth_pass(vertices[None], np.eye(4)[None], projection, 0, 4, True, 4, 4)
    assert_array_equal(maps.depth[0, 0], np.tile([0.546875, 0.515625, 0.484375, 0.453125], (4, 1)))
    result = shadow_receiver(np.array([[0, 0, -2]], dtype), np.array([[-1, 0, 4]], dtype), projection,
                             maps.depth, np.array([True]), slope_scale=0.5 if enabled else 0)
    reference_check(result, dtype, 0.5, 1/64 if enabled else 0, 1 if enabled else 0.5)


def test_perspective_plane_threshold(dtype):
    """For x+z=-2 and near/far 1/5, depth = 5/8 * (1 + ndc_x)."""
    matrix = np.eye(4, dtype=dtype)
    matrix[2:] = [[0, 0, -1.5, -2.5], [0, 0, -1, 0]]
    points = np.array([[[0, 0, -2], [0.5, 0, -2.5], [0, 0, 1]]], dtype)
    normals = np.broadcast_to([1, 0, 1], points.shape)
    result = shadow_receiver(points, normals, np.tile(matrix, (3, 1, 1)), np.full((3, 2, 8), 0.5),
                             np.ones((1, 3), bool), slope_scale=[0, 1, 2], max_bias=[1, 1, 0.25])
    reference_check(result, dtype, [[[0.625]*3, [0.75]*3, [0]*3]], [[[0, 5/32, 0.25]]*2 + [[0]*3]],
                    [[[0, 1, 1], [0, 0, 1], [0]*3]], [[[True]*3, [True]*3, [False]*3]])


def test_world_offset_moves_texel_and_depth(dtype):
    points = np.zeros((1, 3), dtype)
    matrix = np.repeat(np.eye(4)[None], 3, axis=0)
    maps = np.tile([0, 0, 0.3125, 0], (3, 1, 1))
    result = shadow_receiver(points, np.array([[6, 0, -8]], dtype), matrix, maps, np.array([True]),
                             normal_offset=[0, 0.625, 2])
    reference_check(result, dtype, [[0.5, 0.25, 0]], 0, [[0, 0.75, 0]], [[True, True, False]])


def test_edge_clamping_and_invalid_taps(dtype):
    points = np.array([[[-1, 1, 0], [1, 1, 0], [-1, -1, 0], [1, -1, 0], [0, 0, 0], [1, 0, 0]]], dtype)
    maps = np.array([[[np.nan, 0.5], [-1, 1.1]]], dtype)
    result = shadow_receiver(points, np.ones_like(points), np.eye(4)[None], maps, np.ones((1, 6), bool))
    reference_check(result, dtype, 0.5, 0, np.array([0, 1, 0, 0, 0.25, 0.5])[None, :, None])


def test_depth_endpoints_and_constant_cap(dtype):
    points = np.array([[[0, 0, -1], [0, 0, 1], [0, 0, 1.01]]], dtype)
    result = shadow_receiver(points, np.ones_like(points), np.tile(np.eye(4), (2, 1, 1)),
                             np.array([[[0.75]], [[0.74]]]), np.ones((1, 3), bool), bias=0.5, max_bias=0.25)
    reference_check(result, dtype, [[[0, 0], [1, 1], [0, 0]]], [[[0.25, 0.25], [0.25, 0.25], [0, 0]]],
                    [[[1, 1], [1, 0], [0, 0]]], [[[True, True], [True, True], [False, False]]])


def test_invalid_lanes(dtype):
    matrices = np.tile(np.eye(4, dtype=dtype), (8, 1, 1))
    matrices[1, 3, 3] = -1
    matrices[2, 0] = 0
    matrices[3, 1, 2] = np.inf
    matrices[4, 3] = [1, 0, 0, 0]
    matrices[4, 0] = [0, 0, 0, 1]
    points = np.zeros((1, 7, 3), dtype)
    points[0, 1:4, 0] = [np.nan, np.inf, -1.1]
    normals = np.ones_like(points)
    normals[0, 4:6] = [0, 0, 0], [0, np.nan, 0]
    valid = np.arange(7)[None] != 6
    with np.errstate(all='raise'):
        result = shadow_receiver(points, normals, matrices, np.ones((8, 1, 1)), valid,
                                 light_valid=np.arange(8) != 5, bias=[0]*6 + [np.nan, -1])
    expected = np.zeros((1, 7, 8), bool)
    expected[0, 0, 0] = True
    reference_check(result, dtype, expected * 0.5, 0, expected, expected)


def sample(point, normal, matrix, image, offset, scale, base):
    """Intersect adjacent pixel rays with the shifted plane in world space."""
    point = point.astype(float)
    normal = normal.astype(float)
    matrix = matrix.astype(float)
    point += float(offset) * normal / math.hypot(*normal)
    clip = matrix @ np.append(point, 1)
    if clip[3] <= 0 or max(abs(clip[:3])) > clip[3]:
        return 0, 0, 0, False
    horizontal, vertical, axial = clip[:3] / clip[3]
    receiver = (1 + axial) / 2
    height, width = image.shape

    def ray_depth(col, row):
        system = np.array([matrix[0] - col * matrix[3], matrix[1] - row * matrix[3],
                           np.append(normal, -normal @ point)])
        hit = np.linalg.solve(system[:, :3], -system[:, 3])
        projected = matrix @ np.append(hit, 1)
        return (1 + projected[2] / projected[3]) / 2

    across = ray_depth(horizontal + 2 / width, vertical)
    down = ray_depth(horizontal, vertical - 2 / height)
    bias = min(0.125, float(base) + float(scale) * max(abs(across - receiver), abs(down - receiver)))
    center_col = width * (horizontal + 1) / 2
    center_row = height * (1 - vertical) / 2
    visibility = 0.0
    for row in range(-1, height + 1):
        for col in range(-1, width + 1):
            weight = max(0, 1 - abs(row + 0.5 - center_row)) * max(0, 1 - abs(col + 0.5 - center_col))
            stored = image[min(max(row, 0), height - 1), min(max(col, 0), width - 1)]
            if receiver - bias <= float(stored) <= 1 and stored >= 0:
                visibility += weight
    return receiver, bias, visibility, True


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reuse_projection_across_frames(dtype, nenv):
    matrices = np.tile(np.eye(4, dtype=dtype), (nenv, 2, 1, 1))
    matrices[:, 0, 2] = [0, 0, -0.25, -1]
    matrices[:, 1, 2:] = [[0, 0, -1.5, -2.5], [0, 0, -1, 0]]
    matrices[:, 1, 0, 3] = (np.arange(nenv) % 5 - 2) / 8
    matrices[:, 0, 1, 3] = (np.arange(nenv) % 7 - 3) / 16
    source = matrices.copy()
    projection = build_shadow_receiver(source)
    source.fill(0)
    batch, light, row, col = np.indices((nenv, 2, 5, 8))
    scale = np.array([0.625, 1.25], dtype)
    base = ((np.arange(nenv)[:, None] % 4) / 512).astype(dtype)
    for frame in range(2):
        points = np.tile(np.array([[[0.25, -0.375, -2], [0.125, 0, -2.75]],
                                   [[-0.5, 0.25, -3], [0.875, 0.5, -2.5]]], dtype), (nenv, 1, 1, 1))
        points[..., 0] += frame / 8
        normals = np.tile(np.array([[[1, 2, 4], [-2, 1, 3]], [[0, 0, 1], [2, -1, 2]]], dtype), (nenv, 1, 1, 1))
        normals[..., 1] -= frame
        maps = np.where((batch + light + 2 * row + col + frame) % 3, 0.875, 0.0625).astype(dtype)
        offset = np.array([0.125, 0.25 + frame / 8], dtype)
        valid = np.ones(points.shape[:-1], bool)
        valid[frame::5, 1, 0] = False
        active = np.ones((nenv, 2), bool)
        active[2::4, frame] = False
        result = shadow_receiver(points, normals, projection, maps, valid, normal_offset=offset, bias=base,
                                 slope_scale=scale, max_bias=0.125, light_valid=active)
        expected = [np.zeros((*valid.shape, 2), kind) for kind in (float, float, float, bool)]
        for index in np.ndindex(valid.shape):
            env = index[0]
            for lamp in range(2):
                if valid[index] and active[env, lamp]:
                    values = sample(points[index], normals[index], matrices[env, lamp], maps[env, lamp],
                                    offset[lamp], scale[lamp], base[env, 0])
                    for field, value in zip(expected, values, strict=True):
                        field[(*index, lamp)] = value
        reference_check(result, dtype, *expected)


def scene(nenv=7, frame=0):
    rng = np.random.default_rng(153 + frame)
    pnt = rng.uniform(-.85, .85, (nenv, 8, 3)).astype('f')
    normal = rng.uniform(-1, 1, pnt.shape).astype('f')
    normal[..., 2] += 1.25
    matrix = np.tile(np.eye(4, dtype='f'), (nenv, 2, 1, 1))
    matrix[:, 1, 2:] = [[.125, 0, .75, -.125], [0, 0, .25, 1]]
    matrix[:, 1, 0, 3] = (np.arange(nenv) % 7 - 3) / 16
    return dict(pnt=pnt, normal=normal, light_matrix=matrix,
                depth=rng.random((nenv, 2, 5, 8), dtype='f'), valid=np.ones((nenv, 8), bool),
                normal_offset=[0., .125 + frame / 16], bias=rng.random((nenv, 1), dtype='f') / 64,
                slope_scale=[.5, 1.25], max_bias=.125, light_valid=np.ones((nenv, 2), bool))


def kernel_check(args, fields):
    from neuron_sim.render.lighting.shadow_receiver import kernel

    expected = numpy_ref.shadow_receiver(**args)
    result = kernel.ShadowReceiver(*fields)
    assert_array_equal(result.projected, expected.projected)
    errors = []
    for actual, target in zip(result[:3], expected[:3], strict=True):
        assert actual.dtype == target.dtype == np.float32
        assert actual.shape == target.shape
        endpoints = (target == 0) | (target == 1)
        assert_array_equal(actual[endpoints], target[endpoints])
        error = np.abs(actual.astype(float) - target)
        ratio = error / ((1 + np.abs(target.astype(float))) * 16 * np.finfo('f').eps)
        assert ratio.max() <= 1, (np.unravel_index(ratio.argmax(), ratio.shape), ratio.max())
        errors.append((float(error.max()), float(ratio.max())))
    return result


def compile_replay(program, data, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled_support.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](program.function, *next(program.batches(data)),
                                               artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA']
    assert compiler['instruction_counts'](folder)['GATHER'] >= 2
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(*inputs):
        for name, value in zip(program.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for output in outputs:
            output.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True)
        return tuple(np.load(output) for output in outputs)

    return first, replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('compiler', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.lighting.shadow_receiver import kernel

    initial = scene()
    spec, data = kernel.bind(**initial)
    program = kernel.build(spec)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY

    def compare(args, batches):
        shape = (*args['valid'].shape, spec.lights)
        fields = []
        for index, parts in enumerate(zip(*batches, strict=True)):
            for part in parts:
                assert part.dtype == (np.int32 if index == 3 else np.float32)
                assert part.shape == (128, 1, spec.samples, spec.lights)
            fields.append(np.concatenate(parts)[:shape[0]].reshape(shape))
        return kernel_check(args, fields)

    launch = program.simulate_batch
    if request.param == 'compiler':
        first, launch = compile_replay(program, data, tmp_path_factory.mktemp('receiver'))
        compare(initial, [first])

    def execute(args):
        layout, bound = kernel.bind(**args)
        assert layout == spec
        return compare(args, [launch(*batch) for batch in program.batches(bound)])

    return execute


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frames(run, nenv):
    args = scene(nenv)
    first = run(args)
    args['depth'] = 1 - args['depth']
    changed = run(args)
    assert_array_equal(first.bias, changed.bias)
    assert_array_equal(first.receiver_depth, changed.receiver_depth)
    assert np.any(first.visibility != changed.visibility)
    moved = scene(nenv, 1)
    moved['light_matrix'] = numpy_ref.build_shadow_receiver(args['light_matrix'])
    moved['valid'][::3, 1] = False
    moved['light_valid'][1::4, 0] = False
    for name in ('pnt', 'normal', 'valid'):
        moved[name] = moved[name].reshape(nenv, 2, 4, *moved[name].shape[2:])
    result = run(moved)
    assert np.any(result.bias.reshape(first.bias.shape) != first.bias)
    assert np.any(result.receiver_depth.reshape(first.bias.shape) != first.receiver_depth)


@pytest.mark.parametrize('tap', range(4))
def test_tap_threshold(run, tap):
    args = scene(1)
    args.update(bias=.125, slope_scale=0.)
    args['pnt'][:] = [-.0625, -.25, 0.]
    args['depth'].fill(np.nextafter(np.float32(.375), np.float32(0)))
    args['depth'][0, 0, 2 + tap // 2, 3 + tap % 2] = .375
    result = run(args)
    assert_array_equal(result.visibility[..., 0], (.28125, .09375, .46875, .15625)[tap])


def test_dense_reprojection(run):
    args = scene()
    before = run(args)
    args['light_matrix'][:, 1] = [[.75, -.125, .25, .125], [.25, .75, -.125, .25],
                                  [-.125, .25, -.5, .375], [.125, -.25, .125, 1.25]]
    after = run(args)
    for old, new in zip(before, after, strict=True):
        assert_array_equal(old[..., 0], new[..., 0])
    assert np.any(before.bias[..., 1] != after.bias[..., 1])
    assert np.any(before.visibility[..., 1] != after.visibility[..., 1])


def test_invalid_tap_weights(run):
    args = scene(1)
    args.update(bias=0., slope_scale=0.)
    args['pnt'][:] = [-.0625, -.25, 0.]
    args['depth'][0, 0, 2:4, 3:5] = [[np.nan, -1], [np.nextafter(np.float32(.5), np.float32(1)), 2]]
    assert_array_equal(run(args).visibility[..., 0], .46875)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf, -.25, 1.25])
def test_bad_lanes(run, bad):
    args = scene()
    args['normal'][0, 0] = 0
    args['normal'][0, 1, 1] = bad
    args['pnt'][0, 2, 0] = bad
    args['light_matrix'][1, 0, 1] = 0
    args['light_matrix'][2, 1, 3, 3] = -1
    args['light_matrix'][3, 1, 1, 2] = bad
    args['bias'][4] = bad
    args['depth'][5, 0] = bad
    args['light_matrix'][6, 1, 3] = [1, 0, 0, 0]
    args['light_matrix'][6, 1, 0] = [0, 0, 0, 1]
    args['pnt'][6, 0] = 0
    args['normal'][6, 0] = [0, 0, 1]
    result = run(args)
    assert not result.projected[6, 0, 1]
    assert_array_equal(result.visibility[5, :, 0], 0)


@pytest.mark.parametrize('scale', [0., .5, 4.])
def test_grazing_and_clip(run, scale):
    args = scene()
    args.update(bias=.03125, slope_scale=scale, max_bias=.25, normal_offset=0.)
    args['normal'][:, :2] = [[1, 0, 0], [0, 1, 0]]
    args['pnt'][:, 2:] = [[-1, 1, -1], [1, -1, 1], [1.01, 0, 0], [0, -1.01, 0],
                          [0, 0, -1.01], [0, 0, 1.01]]
    result = run(args)
    assert_array_equal(result.bias[:, :2, 0], .25 if scale else .03125)
    assert_array_equal(result.projected[:, 4:, 0], 0)


@pytest.mark.parametrize('name', ['normal_offset', 'bias', 'slope_scale', 'max_bias'])
def test_dynamic_parameters(run, name):
    args = scene()
    args[name] = np.full((7, 2), .0625, 'f')
    before = run(args)
    args[name][:3, 0] = [-1, np.inf, np.nan]
    args[name][3:, 0] = .25
    after = run(args)
    assert_array_equal(after.projected[:3, :, 0], 0)
    for old, new in zip(before, after, strict=True):
        assert_array_equal(old[..., 1], new[..., 1])
    if name == 'normal_offset':
        assert np.any(before.receiver_depth[3:, :, 0] != after.receiver_depth[3:, :, 0])
    else:
        assert np.any(before.bias[3:, :, 0] != after.bias[3:, :, 0])


@pytest.mark.simulator
def test_nki_public_snapshot():
    from neuron_sim.render.lighting.shadow_receiver import kernel

    args = scene(1)
    matrix = args['light_matrix'][0]
    projection = numpy_ref.build_shadow_receiver(matrix)
    matrix.fill(0)
    args.update(light_matrix=projection, depth=args['depth'][0])
    result = kernel.shadow_receiver(**args)
    kernel_check(args, result)
    assert result.projected.dtype == np.bool_
