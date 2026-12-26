"""Independent projection and analytic raster checks for lens distortion.

Then the same runtime camera bindings exercised in NKI and in scheduled trn2 BIR.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.core.camera_distortion.reference import camera_distortion
from neuron_sim.render.core.camera_distortion.reference import camera_distortion as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _frame(dtype, shape=(1, 1, 5, 8)):
    env, cam, row, col = np.indices(shape)
    rgb = np.stack((col, row, env + 2 * cam), axis=-1).astype(dtype)
    geomid = np.arange(np.prod(shape), dtype=np.int64).reshape(shape) + 2**54
    depth = (geomid - 2**54 + 1).astype(dtype)
    lens = np.tile(np.array([6.25, 5.75, 3.125, 2.625], dtype), (shape[1], 1))
    return rgb, depth, geomid, np.ones(shape, bool), lens, np.zeros((shape[1], 5), dtype)


def _check(actual, expected):
    error = np.abs(actual.astype(np.float64) - expected) / (1 + np.abs(expected))
    ratio = error.max() / (16 * np.finfo(actual.dtype).eps)
    assert ratio <= 1


def _invalid(frame, mask):
    assert np.any(mask)
    for field, value in zip(frame, (0, -1, -1, False, 0), strict=True):
        np.testing.assert_array_equal(field[mask], value)


@pytest.mark.parametrize('size', [(1, 1), (1, 8), (5, 1), (5, 8)])
def test_identity(dtype, size):
    inputs = _frame(dtype, (7, 2, *size))
    result = camera_distortion(*inputs)
    for actual, expected in zip(result[:4], inputs[:4], strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(result.source_xy, inputs[0][..., :2] + 0.5, strict=True)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_forward_reconstruction(dtype, nenv):
    rgb, depth, geomid, valid, lens, coeff = _frame(dtype, (nenv, 3, 5, 8))
    lens[1:] = [[7, 6, 3.75, 2.25], [5, 7, 4.25, 2.75]]
    coeff[:] = [[0.31, -0.025, 0, 0, 0.04], [0, 0, 0.014, -0.021, 0], [0.23, 0.02, -0.01, 0.015, -0.01]]
    coeff = np.tile(coeff, (nenv, 1, 1))
    coeff[:, 2, 0] += np.arange(nenv, dtype=dtype) / 1024
    result = camera_distortion(rgb, depth, geomid, valid, lens, coeff)
    assert result.valid[:, (0, 2)].all()
    tangent_mask = np.ones((nenv, 5, 8), bool)
    tangent_mask[:, 0, :] = False
    tangent_mask[:, :, -1] = False
    np.testing.assert_array_equal(result.valid[:, 1], tangent_mask)
    _invalid(result, ~result.valid)
    env, cam, row, col = np.nonzero(result.valid)
    pixel_x, pixel_y = result.source_xy[result.valid].astype(np.float64).T
    fx, fy, cx, cy = lens[cam].astype(np.float64).T
    k1, k2, p1, p2, k3 = coeff[env, cam].astype(np.float64).T
    norm_x, norm_y = (pixel_x - cx) / fx, (pixel_y - cy) / fy
    radius = np.hypot(norm_x, norm_y)
    factor = 1 + k1 * radius**2 + k2 * radius**4 + k3 * radius**6
    proj_x = factor * norm_x + 2 * p1 * norm_x * norm_y + p2 * (3 * norm_x**2 + norm_y**2)
    proj_y = factor * norm_y + 2 * p2 * norm_x * norm_y + p1 * (norm_x**2 + 3 * norm_y**2)
    expected = np.stack((col + 0.5, row + 0.5), axis=-1)
    projected = np.stack((cx + fx * proj_x, cy + fy * proj_y), axis=-1)
    ratio = (abs(projected - expected) / (1 + expected)).max() / (16 * np.finfo(dtype).eps)
    assert ratio <= 1
    assert result.rgb.dtype == result.source_xy.dtype == dtype
    _check(result.rgb[result.valid], np.stack((pixel_x - 0.5, pixel_y - 0.5, env + 2 * cam), axis=-1))
    nearest = env, cam, pixel_y.astype(int), pixel_x.astype(int)
    np.testing.assert_array_equal(result.geomid[result.valid], geomid[nearest], strict=True)
    np.testing.assert_array_equal(result.depth[result.valid], depth[nearest], strict=True)


@pytest.mark.parametrize('tap,weight', [(0, 0.375), (1, 0.375), (2, 0.125), (3, 0.125)])
def test_inverse_color_block(dtype, tap, weight):
    rgb, depth, geomid, valid, lens, coeff = _frame(dtype)
    lens[:] = [3, 1.5, 0.5, 1]
    coeff[:, 0] = 2
    rgb.fill(0)
    rgb[0, 0, 1 + tap // 2, 1 + tap % 2] = [1, 2, 4]
    result = camera_distortion(rgb, depth, geomid, valid, lens, coeff)
    index = (0, 0, 2, 3)
    assert result.valid[index]
    _check(result.source_xy[index], np.array([2, 1.75]))
    _check(result.rgb[index], np.array([1, 2, 4]) * weight)
    assert result.geomid[index] == 2**54 + 10
    assert result.depth[index] == 11


def test_masked_taps_and_nearest(dtype):
    rgb, depth, geomid, valid, lens, coeff = _frame(dtype, (2, 1, 5, 8))
    lens[:] = [3, 1.5, 0.5, 1]
    coeff[:, 0] = 2
    rgb.fill(1)
    rgb[0, 0, 1, 1] = np.nan
    valid[1, 0, 1, 2] = False
    result = camera_distortion(rgb, depth, geomid, valid, lens, coeff)
    _check(result.rgb[0, 0, 2, 3], np.full(3, 0.625))
    _invalid(result, (1, 0, 2, 3))


def test_offscreen_and_fold(dtype):
    inputs = _frame(dtype, (1, 2, 1, 7))
    inputs[4][:] = [3, 1, 3.5, 0.5]
    inputs[5][:, 0] = [-0.05, -1]
    result = camera_distortion(*inputs)
    expected = np.array([[0, 1, 1, 1, 1, 1, 0], [0, 0, 1, 1, 1, 0, 0]], bool)
    np.testing.assert_array_equal(result.valid[0, :, 0], expected)
    _invalid(result, ~result.valid)
    assert result.source_xy[0, 0, 0, 5, 0] > 5.5


def test_tangential_quadratic(dtype):
    inputs = _frame(dtype, (1, 1, 1, 8))
    inputs[4][:] = [4, 1, 0.5, 0.5]
    inputs[5][0, 3] = 0.25
    result = camera_distortion(*inputs)
    offset = (np.sqrt(1 + 0.75 * np.arange(8)) - 1) * 8 / 3
    assert result.valid.all()
    _check(result.source_xy[0, 0, 0, :, 0], offset + 0.5)
    _check(result.rgb[0, 0, 0, :, 0], offset)
    nearest = np.floor(offset + 0.5).astype(int)
    np.testing.assert_array_equal(result.geomid[0, 0, 0], 2**54 + nearest)
    np.testing.assert_array_equal(result.depth[0, 0, 0], 1 + nearest)


def test_unconverged_in_bounds(dtype):
    inputs = _frame(dtype, (1, 1, 1, 3))
    inputs[4][:] = [1, 1, 1.5, 0.5]
    inputs[5][0, 0] = 1e8
    result = camera_distortion(*inputs)
    assert result.valid[0, 0, 0, 1]
    _invalid(result, np.array([[[[True, False, True]]]]))


def test_bad_cameras_and_pixels(dtype):
    rgb, depth, geomid, valid, lens, coeff = _frame(dtype, (7, 2, 5, 8))
    lens = np.tile(lens, (7, 1, 1))
    lens[:5, 0, 0] = [0, -1, np.nan, np.inf, np.finfo(dtype).tiny]
    lens[5, 0, 3] = np.inf
    lens[6, 0, 1] = 0
    coeff[0, 0] = 1
    depth[0, 1, 0, :3] = [-1, np.inf, np.nan]
    geomid[0, 1, 0, 3] = -1
    valid[0, 1, 0, 4] = False
    rgb[0, 1, 0, 5, 2] = np.inf
    with np.errstate(all='raise'):
        result = camera_distortion(rgb, depth, geomid, valid, lens, coeff)
    mask = np.zeros(valid.shape, bool)
    mask[:, 0] = True
    mask[0, 1, 0, :6] = True
    _invalid(result, mask)
    assert result.valid[~mask].all()
    coeff[1, 4] = np.nan
    _invalid(camera_distortion(rgb, depth, geomid, valid, lens, coeff), np.ones_like(mask))


@pytest.mark.parametrize('field', range(6))
def test_contract(field):
    inputs = list(_frame(np.float32))
    inputs[field] = inputs[field].astype(np.float64)
    with pytest.raises(TypeError):
        camera_distortion(*inputs)
    inputs[field] = inputs[field][..., :-1]
    with pytest.raises(ValueError):
        camera_distortion(*inputs)


CASES = ('identity', 'asymmetric', 'edges', 'taps', 'missing', 'cameras', 'residual', 'tail')


def scene(case):
    nenv = {'identity': 1, 'edges': 1, 'tail': 129}.get(case, 7)
    shape = (nenv, 2, 4, 5)
    env, camera, row, col = np.indices(shape)
    rgb = np.stack((col / 4, row / 3, (camera + env + row * col) % 7 / 6), axis=-1).astype(np.float32)
    depth = np.arange(1, 1 + env.size, dtype=np.float32).reshape(shape)
    geomid = 2**54 + 2**25 + depth.astype(np.int64) * 13
    valid = np.ones(shape, bool)
    intrinsics = np.array([[3, 2, 2.5, 1.5], [4, 3, 2, 2.2]], np.float32)
    coeff = np.zeros((2, 5), np.float32)
    if case in ('asymmetric', 'tail'):
        coeff[:] = [[.31, -.04, .026, -.018, .012], [.12, .03, -.08, .04, -.004]]
        intrinsics = np.tile(intrinsics, (nenv, 1, 1))
        intrinsics[:, 0, 0] += np.arange(nenv) / 100
        if case == 'tail':
            coeff = np.tile(coeff, (nenv, 1, 1))
            coeff[:, 1, 2] += np.arange(nenv) / 900
            valid[-1, 0, 1, 2] = False
    elif case == 'edges':
        intrinsics[1] = intrinsics[0]
        coeff[:, 0] = [-.05, -1]
    elif case in ('taps', 'missing'):
        intrinsics[:] = [[3, 1.5, .5, 1], [1.5, 3, 1, .5]]
        coeff[:, 0] = 2
        rgb.fill(0)
        for tap in range(4):
            rgb[tap, 0, 1 + tap // 2, 1 + tap % 2] = [1, 2, 4]
        if case == 'missing':
            rgb.fill(1)
            rgb[0, 0, 1, 1, 2] = np.nan
            valid[1, 0, 1, 2] = False
            depth[2:5, 0, 1, 2] = [0, np.inf, np.nan]
            geomid[5, 0, 1, 2] = -2
            rgb[6, 0, 1, 2, 0] = np.inf
    elif case == 'cameras':
        intrinsics = np.tile(intrinsics, (nenv, 1, 1))
        intrinsics[:4, 0, 0] = [0, -1, np.nan, np.inf]
        intrinsics[4, 0, 1] = 0
        intrinsics[5, 0, 3] = np.inf
        coeff = np.tile(coeff, (nenv, 1, 1))
        coeff[6, 0, 4] = np.nan
    elif case == 'residual':
        intrinsics[0] = [1, 1, 1.5, .5]
        coeff[0, 0] = 1e8
        coeff[1, 3] = .25
    return rgb, depth, geomid, valid, intrinsics, coeff


def check(case, inputs, result):
    expected = reference(*inputs)
    for field in ('valid', 'geomid', 'depth'):
        assert_array_equal(getattr(result, field), getattr(expected, field), strict=True)
    for field in ('rgb', 'source_xy'):
        actual, target = getattr(result, field), getattr(expected, field)
        assert actual.dtype == target.dtype == np.float32
        assert actual.shape == target.shape
        assert_array_equal(actual[~expected.valid], 0.)
        bound = (1 + np.abs(target.astype(np.float64))) * 16 * np.finfo(np.float32).eps
        ratio = np.abs(actual.astype(np.float64) - target) / bound
        assert ratio.max() <= 1
    if case == 'identity':
        for actual, original in zip(result[:4], inputs[:4], strict=True):
            assert_array_equal(actual, original)
    elif case == 'taps':
        assert_array_equal(result.source_xy[0, 0, 2, 3], [2, 1.75])
        assert_array_equal(result.source_xy[0, 1, 3, 2], [1.75, 2])
        weights = np.array([.375, .375, .125, .125])
        assert_array_equal(result.rgb[:4, 0, 2, 3], weights[:, None] * [1, 2, 4])
        for field, source in ((result.geomid, inputs[2]), (result.depth, inputs[1])):
            assert_array_equal(field[:, 0, 2, 3], source[:, 0, 1, 2])
            assert_array_equal(field[:, 1, 3, 2], source[:, 1, 2, 1])
    elif case == 'missing':
        assert_array_equal(result.rgb[0, 0, 2, 3], .625)
        assert not result.valid[1:, 0, 2, 3].any()
    elif case == 'edges':
        assert_array_equal(result.valid[0, :, 1], [[0, 1, 1, 1, 0], [0, 1, 1, 1, 0]])
    elif case == 'cameras':
        assert not result.valid[:, 0].any() and result.valid[:, 1].all()
    elif case == 'residual':
        assert result.valid[:, 0].sum() == len(result.valid)
    elif case == 'tail':
        assert result.valid[0, 0, 1, 2] and not result.valid[128, 0, 1, 2]


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_level1(case):
    from neuron_sim.render.core.camera_distortion import kernel as lens

    inputs = scene(case)
    check(case, inputs, lens.camera_distortion(*inputs))


@pytest.mark.simulator
def test_level1_one_row_int32():
    from neuron_sim.render.core.camera_distortion import kernel as lens

    inputs = list(scene('identity'))
    inputs[:4] = [field[:, :1, :1] for field in inputs[:4]]
    inputs[2] = inputs[2].astype(np.int32)
    inputs[4:] = [field[:1] for field in inputs[4:]]
    check('identity', inputs, lens.camera_distortion(*inputs))


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.render.core.camera_distortion import kernel as lens
    from neuron_sim.runtime import conv as _conv

    folder = tmp_path_factory.mktemp('camera_distortion')
    compiler = compiled_support.namespace()
    spec, data = lens.bind(*scene('identity'))
    kernel = lens.build(spec)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *next(kernel.batches(data)),
                                               artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == kernel.instructions['DMA']
    assert compiler['instruction_counts'](folder)['GATHER'] > 0
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = (work / 'act_info.json').resolve(strict=True)
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(batch):
        for name, value in zip(kernel.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink(missing_ok=True)
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    def run(inputs):
        layout, bound = lens.bind(*inputs)
        assert layout == spec
        batches = [replay(batch) for batch in kernel.batches(bound)]
        assert len(batches) == (bound.nenv + 127) // 128
        fields = []
        for parts, sample, name in zip(zip(*batches, strict=True), first, kernel.writes, strict=True):
            assert all(part.shape == sample.shape and part.dtype == sample.dtype for part in parts)
            fields.append(np.concatenate(parts)[:bound.nenv].reshape(getattr(bound, name).shape))
        rgb, depth, ids, valid, coords = fields
        assert valid.dtype == ids.dtype == np.int32
        assert_array_equal(valid, valid.astype(bool))
        return lens.DistortedFrame(rgb, depth, ids.view(np.int64), valid.astype(bool), coords)

    return run


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_level2(compiled, case):
    inputs = scene(case)
    check(case, inputs, compiled(inputs))
