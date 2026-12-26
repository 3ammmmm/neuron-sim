"""Replay independent atlas batches against both levels of the same NKI program, compared with the float32 texture and material samplers."""

import math
import subprocess
from importlib.util import find_spec
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.texture.texture_anisotropic import reference
from neuron_sim.render.texture.texture_anisotropic.reference import (_axes, sample_material_anisotropic,
                                                                      sample_texture_anisotropic)
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def frame(nenv):
    rng = np.random.default_rng(145 + nenv)
    atlas = [rng.random((10, 24, 3), dtype=np.float32), rng.integers(0, 256, (7, 15, 3), dtype=np.uint8),
             rng.random((4, 9, 3), dtype=np.float32)]
    layout = [[(1, 1, 8, 16), (2, 3, 4, 8), (1, 2, 2, 4)], [(1, 18, 8, 4), (1, 12, 4, 2)], [(0, 0, 1, 1)]]
    atlas[0][0, 0] = 0
    texid = np.tile([0, 0, 1, 0, 0, 1, 0, 2], (nenv, 1))
    uv = rng.uniform(-.4, 1.4, (*texid.shape, 2)).astype(np.float32)
    uv[:, 0] = (.25, .375)
    uv[:, 2] = (1, 0)
    dx = np.empty_like(uv)
    dy = np.empty_like(uv)
    dx[:] = [[0, 0], [4, 3], [6, 0], [-3, 4], [22.5, 0], [0, 0], [1, -6], [0, 0]]
    dy[:] = [[0, 0], [2, -1], [0, 1.5], [1, 2], [0, 0], [0, 4.5], [3, 1], [0, 0]]
    size = np.stack((np.where(texid == 1, 4, 16), np.full_like(texid, 8)), axis=-1)
    dx /= size
    dy /= size
    return atlas, layout, texid, uv, dx, dy, np.ones_like(texid, bool)


def check(args, options, outputs):
    expected, mask = sample_texture_anisotropic(*args, **options)
    colors, sampled = (np.concatenate(parts)[:len(mask)] for parts in zip(*outputs, strict=True))
    assert colors.shape == (len(mask), 1, mask.shape[1], 3) and colors.dtype == np.float32
    assert sampled.shape == (len(mask), 1, mask.shape[1], 1)
    np.testing.assert_array_equal(sampled[:, 0, :, 0], mask.astype(np.int32), strict=True)
    colors = colors[:, 0]
    np.testing.assert_array_equal(colors[~mask], 0.)
    error = np.abs(colors.astype(np.float64) - expected)
    ratio = error / (np.abs(expected.astype(np.float64)) + 1) / (16 * np.finfo(np.float32).eps)
    assert ratio.max() <= 1
    return colors


def compiled(kernel, data, options, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled_support.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, initial = compiler['compile_trn2'](kernel.function, *next(kernel.batches(data)),
                                                artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert compiler['instruction_counts'](folder)['GATHER'] >= 24
    check(frame(7), options, [initial])
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(2)]

    def replay(*inputs):
        for name, value in zip(kernel.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return replay


@pytest.fixture(scope='module', params=[pytest.param('level1', marks=pytest.mark.simulator),
                                        pytest.param('level2', marks=pytest.mark.compiled)])
def level(request):
    return request.param


@pytest.fixture(scope='module', params=[{}, {'modes': ('repeat', 'mirror'), 'max_samples': 3},
                                       {'modes': ('mirror', 'repeat'), 'max_samples': 1}])
def options(request):
    return request.param


@pytest.fixture(scope='module')
def run(options, level, tmp_path_factory):
    from neuron_sim.render.texture.texture_anisotropic import kernel as texture_anisotropic
    from neuron_sim.runtime import conv as _conv

    spec, data = texture_anisotropic.bind(*frame(7), **options)
    kernel = texture_anisotropic.build(spec)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    launch = kernel.simulate_batch
    if level == 'level2':
        launch = compiled(kernel, data, options, tmp_path_factory.mktemp('anisotropic'))

    def execute(args):
        current, data = texture_anisotropic.bind(*args, **options)
        assert current == spec
        with np.errstate(over='ignore', invalid='ignore'):
            outputs = [launch(*batch) for batch in kernel.batches(data)]
        assert len(outputs) == (data.nenv + 127) // 128
        return check(args, options, outputs)

    return execute


def test_capped_stripes(run, options):
    args = frame(1)
    atlas, _, _, uv, dx, dy, _ = args
    atlas[0][1:9, 1:17] = 0
    atlas[0][1:9, 1:17:2] = 1
    uv[0, :2] = (7.5 / 16, .5)
    dx[0, :2] = [(2, 0), (0, 0)]
    dy[0, :2] = 0
    colors = run(args)
    expected = {16: 12 / 16, 3: 4 / 9, 1: 0}[options.get('max_samples', 16)]
    assert np.all(np.abs(colors[0, 0].astype(np.float64) - expected) <= 16 * np.finfo(np.float32).eps * (1 + expected))
    np.testing.assert_array_equal(colors[0, 1], 0.)


@pytest.mark.parametrize('nenv', [1, 129])
def test_rotated_and_tail(run, nenv):
    args = frame(nenv)
    colors = run(args)
    np.testing.assert_array_equal(colors[:, -1], 0.)
    if nenv > 1:
        assert not np.array_equal(colors[0, 1], colors[-1, 1])


def test_runtime_changes(run):
    args = frame(7)
    atlas, layout, _, _, dx, dy, _ = args
    original = run(args)
    dx[:, 0], dy[:, 0] = (2 / 16, 0), (0, 2 / 8)
    circle = run(args)
    assert np.all(circle[:, 0] != original[:, 0])
    layout[0][1] = (0, 0, 4, 8)
    moved = run(args)
    assert np.all(moved[:, 0] != circle[:, 0])
    atlas[1][:4, :8] = [255, 0, 255]
    changed = run(args)
    np.testing.assert_array_equal(changed[:, 0], np.tile([1, 0, 1], (7, 1)))
    np.testing.assert_array_equal(changed[:, 2], original[:, 2])


def test_invalid_and_degenerate(run):
    args = frame(7)
    _, _, texid, uv, dx, dy, valid = args
    texid[0, :3] = -1, 3, 2**32
    uv[0, 3, 0], dx[0, 4, 1], dy[0, 5, 0] = np.inf, -np.inf, np.nan
    valid[0, 6] = False
    dx[1, 0, 0] = np.finfo(np.float32).max
    dx[2, 0], dy[2, 0] = (.25, .25), (-.125, -.125)
    dx[3, 0], dy[3, 0] = (.03125, 0), (0, .0625)
    dx[4, 0], dy[4, 0] = (1, 0), (0, 1)
    colors = run(args)
    np.testing.assert_array_equal(colors[0], 0.)
    np.testing.assert_array_equal(colors[3, 0], colors[5, 0])


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def sample(request, tmp_path_factory):
    from neuron_sim.render.texture.texture_anisotropic import kernel as device
    from neuron_sim.runtime import conv as _conv

    options = dict(modes=('repeat', 'mirror'), max_samples=3)
    spec, data = device.bind(*frame(7), **options)
    kernel = device.build(spec)
    assert kernel.reads == device.BINDING.reads and kernel.writes == device.BINDING.writes
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    launch = kernel.simulate_batch
    if request.param == 'trn2':
        launch = compiled(kernel, data, options, tmp_path_factory.mktemp('texture'))

    def run(args):
        current, data = device.bind(*args, **options)
        assert current == spec
        with np.errstate(over='ignore', invalid='ignore'):
            batches = [launch(*batch) for batch in kernel.batches(data)]
            assert len(batches) == (data.nenv + 127) // 128
            return check(args, options, batches)

    return run


def test_rotated_stripes_tail(sample):
    args = frame(129)
    atlas, layout, _, _, dx, dy, _ = args
    for level, (top, left, height, width) in enumerate(layout[0]):
        row, col = np.indices((height, width))
        patch = atlas[level][top:top + height, left:left + width]
        patch[..., 0] = ((row + col) % 3 == 0) * (255 if patch.dtype == np.uint8 else 1)
    dx[:, 0] = (6 / 16, 8 / 8)
    dy[:, 0] = np.linspace(.375, .625, 129, dtype=np.float32)[:, None] * np.array([-4 / 16, 3 / 8])
    colors = sample(args)
    assert not np.array_equal(colors[0, 0], colors[-1, 0])


def test_nearly_circular(sample):
    args = frame(7)
    dx, dy = args[4:6]
    stretch = 1 + np.ldexp(5., -np.arange(12, 19))
    dx[:, :2] = np.array([3 / 16, 4 / 8]) * stretch[:, None, None]
    dy[:, :2] = (-4 / 16, 3 / 8), (4 / 16, -3 / 8)
    dx[:, 3] = np.array([1.3 / 16, 1.7 / 8]) * stretch[:, None]
    dy[:, 3] = (-1.7 / 16, 1.3 / 8)
    sample(args)


def test_circle_and_replacement(sample):
    args = frame(1)
    atlas, layout, _, _, dx, dy, _ = args
    point = sample(args)
    dx[:, 0], dy[:, 0] = (2 / 16, 0), (0, 2 / 8)
    circle = sample(args)
    assert not np.array_equal(point[:, 0], circle[:, 0])
    top, left, height, width = layout[0][1]
    atlas[1][top:top + height, left:left + width] = (0, 255, 255)
    changed = sample(args)
    np.testing.assert_array_equal(changed[0, 0], [0, 1, 1])
    np.testing.assert_array_equal(changed[:, 2], circle[:, 2])


def test_thin_budget(sample):
    args = frame(1)
    atlas, _, _, uv, dx, dy, _ = args
    atlas[0][1:9, 1:17] = 0
    atlas[0][1:9, 1:17:2] = 1
    uv[0, :2] = (7.5 / 16, .5)
    dx[0, :2] = (2, 0), (0, 0)
    dy[0, :2] = (0, 2.**-20)
    colors = sample(args)
    assert np.all(colors[0, 0] > colors[0, 1])


def test_local_seams(sample):
    args = frame(5)
    uv = args[3]
    uv[:, :3] = (0, 1), (1, 0), (-1, 2)
    uv[:, 3] = (-2, -1)
    sample(args)


def test_tap_overflow_and_invalid(sample):
    args = frame(7)
    atlas, _, ids, uv, dx, dy, valid = args
    atlas[0][0, 0] = (1, .5, 0)
    limit = np.finfo(np.float32).max
    ids[0, :3] = -1, 3, 2**32
    uv[0, 3, 0], dx[0, 4, 1], dy[0, 5, 0] = np.inf, -np.inf, np.nan
    valid[0, 6] = False
    uv[:2, 7, 0] = limit, 0
    dx[:2, 7, 0] = limit
    colors = sample(args)
    np.testing.assert_array_equal(colors[0], 0.)
    np.testing.assert_array_equal(colors[1, 7], [1, .5, 0])


def scene(case, nenv):
    rng = np.random.default_rng(187 + nenv)
    atlas = [rng.random((10, 16, 3), dtype=np.float32), rng.integers(256, size=(6, 9, 3), dtype=np.uint8),
             rng.random((4, 5, 3), dtype=np.float32)]
    layout = [[(1, 1, 8, 8), (1, 1, 4, 4), (1, 1, 2, 2)], [(1, 9, 8, 4), (1, 5, 4, 2)]]
    color = (0, (1., 1.), (0., 0.), ('clamp', 'repeat'))
    normal = (1, (-2., .5), (.125, -.25), ('mirror', 'clamp'))
    surface = (0, (.5, -1.), (-.25, .75), ('repeat', 'mirror'))
    bindings = [(color, normal, surface), (normal, None, color), (None, None, None)]
    constants = rng.random((3, 3, 3), dtype=np.float32)
    ids = np.tile([0, 1, 2, 0], (nenv, 1))
    valid = np.ones_like(ids, bool)
    uv = rng.uniform(-.5, 1.5, (*ids.shape, 2)).astype(np.float32)
    dx, dy = np.zeros_like(uv), np.zeros_like(uv)
    if case == 'oblique':
        dx[:] = (4, 3), (-3, 4), (0, 0), (1, -6)
        dy[:] = (2, -1), (1, 2), (0, 0), (3, 1)
    elif case == 'capped':
        dx[:] = (26, 0), (0, -22), (0, 0), (-12, 16)
    elif case == 'edges':
        uv[:] = (0, 1), (1, 0), (.5, .5), (-1, 2)
        for level, image in enumerate(atlas):
            image.fill(91)
            for index, chain in enumerate(layout):
                if level < len(chain):
                    top, left, height, width = chain[level]
                    color = np.eye(3)[index] * (255 if image.dtype == np.uint8 else 1)
                    image[top:top + height, left:left + width] = color
        dx[:, 3], dy[:, 3] = (3, 0), (0, 2)
    elif case == 'invalid':
        ids[0] = -1, 3, 2**32, 0
        valid[0, 3] = False
        uv[1, 0, 0], dx[1, 1, 1], dy[1, 2, 0] = np.nan, np.inf, -np.inf
        uv[1, 3, 0] = np.finfo(np.float32).max
        dx[2, 0, 0] = np.finfo(np.float32).max
        dy[2, 3, 1] = np.finfo(np.float32).max
    elif case == 'tail':
        ids[:] = rng.integers(0, 3, ids.shape)
        dx[:] = rng.uniform(-5, 5, dx.shape)
        dy[:] = rng.uniform(-3, 3, dy.shape)
        ids[-1] = 0, 1, 2, 0
        dx[-1, 0], dy[-1, 0] = (2, 0), (0, 2)
    else:
        assert case == 'point'
    return atlas, layout, bindings, constants, ids, uv, dx / 8, dy / 8, valid


def compile_batch(kernel, batch, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled_support.namespace()
    folder.mkdir()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
        neff, outputs = compiler['compile_trn2'](kernel.function, *batch, artifacts_dir=str(folder),
                                                simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    return outputs


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv,budget', [('point', 1, 1), ('oblique', 7, 16), ('capped', 5, 3),
                                              ('edges', 3, 4), ('invalid', 3, 2), ('tail', 129, 8)])
def test_material(case, nenv, budget, level, tmp_path):
    from neuron_sim.render.texture.texture_anisotropic import kernel as device
    from neuron_sim.runtime import conv as _conv

    args = scene(case, nenv)
    spec, data = device.bind_material(*args, max_samples=budget)
    kernel = device.build(spec)
    assert kernel.reads == device.MATERIAL_BINDING.reads and kernel.writes == device.MATERIAL_BINDING.writes
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    with np.errstate(over='ignore', invalid='ignore'):
        if level == 'nki':
            actual = kernel.simulate(data)
            values, texid, sampled = actual.values, actual.texid, actual.sampled
        else:
            batches = [compile_batch(kernel, batch, tmp_path / str(index))
                       for index, batch in enumerate(kernel.batches(data))]
            assert len(batches) == (nenv + 127) // 128
            values, texid, sampled = (np.concatenate(parts)[:nenv].reshape(getattr(data, name).shape)
                                      for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True))
            np.testing.assert_array_equal(sampled, sampled.astype(bool))
        expected, ids, mask = reference.sample_material_anisotropic(*args, max_samples=budget)
    np.testing.assert_array_equal(texid, ids)
    np.testing.assert_array_equal(sampled, mask)
    np.testing.assert_array_equal(values[~mask], expected[~mask], strict=True)
    assert values.dtype == expected.dtype == np.float32 and values.shape == expected.shape
    error = np.abs(values.astype(np.float64) - expected)
    ratio = error / (np.abs(expected.astype(np.float64)) + 1) / (16 * np.finfo(np.float32).eps)
    assert ratio.max() <= 1


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def address(index, size, mode):
    if mode == 'clamp':
        return min(size - 1, max(0, index))
    period, local = divmod(index, size)
    return size - 1 - local if mode == 'mirror' and period % 2 else local


def integrate(images, center, dx, dy, modes, limit):
    height, width = images[0].shape[:2]
    jacobian = np.diag([float(width), float(height)]) @ np.column_stack((dx, dy))
    axes, (major, minor), _ = np.linalg.svd(jacobian)
    if jacobian[0, 0] * jacobian[1, 1] == jacobian[0, 1] * jacobian[1, 0]:
        major, minor = math.hypot(*jacobian.flat), 0
    depth = min(len(images) - 1, math.log2(max(1, minor)))
    count = min(limit, max(1, math.ceil(major / max(minor, 1))))
    color = np.zeros(3)
    for tap in range(count):
        distance = major * (2 * tap + 1 - count) / (2 * count)
        point = center + distance * axes[:, 0] / [width, height]
        for level in range(math.floor(depth), math.ceil(depth) + 1):
            image = images[level]
            rows, cols = image.shape[:2]
            horizontal, vertical = point * [cols, rows] - .5
            for row in (math.floor(vertical), math.floor(vertical) + 1):
                for col in (math.floor(horizontal), math.floor(horizontal) + 1):
                    texel = image[address(row, rows, modes[1]), address(col, cols, modes[0])]
                    weight = (1 - abs(row - vertical)) * (1 - abs(col - horizontal)) * (1 - abs(level - depth))
                    color += texel.astype(float) * weight / (255 if image.dtype == np.uint8 else 1)
    return color / count


def reference_check(atlas, layout, texid, uv, dx, dy, valid, modes=('clamp', 'clamp'), limit=16):
    chains = [[atlas[level][top:top + height, left:left + width].copy()
               for level, (top, left, height, width) in enumerate(chain)] for chain in layout]
    expected = np.zeros((*texid.shape, 3))
    mask = np.zeros(texid.shape, bool)
    for pixel in np.ndindex(texid.shape):
        index = int(texid[pixel])
        if valid[pixel] and 0 <= index < len(chains) and np.isfinite([uv[pixel], dx[pixel], dy[pixel]]).all():
            expected[pixel] = integrate(chains[index], uv[pixel], dx[pixel], dy[pixel], modes, limit)
            mask[pixel] = True
    rgb, sampled = sample_texture_anisotropic(atlas, layout, texid, uv, dx, dy, valid, modes=modes, max_samples=limit)
    np.testing.assert_array_equal(sampled, mask, strict=True)
    assert rgb.dtype == uv.dtype and rgb.shape == expected.shape
    np.testing.assert_array_equal(rgb[~mask], 0)
    ratio = np.abs(rgb - expected) / (1 + np.abs(expected)) / (16 * np.finfo(uv.dtype).eps)
    assert ratio.max() <= 1
    return rgb


def stripes(dtype):
    layout = [[(1, 1, 8, 16), (2, 3, 4, 8), (0, 2, 2, 4)], [(1, 17, 8, 4), (2, 1, 4, 2)]]
    atlas = [np.full((10, 22, 3), -1000, dtype) for _ in range(3)]
    for index, chain in enumerate(layout):
        for level, (top, left, height, width) in enumerate(chain):
            rows, cols = np.indices((height, width))
            patch = atlas[level][top:top + height, left:left + width]
            patch[..., 0] = ((cols + 2 * rows) % 5 < 2) + index * 4
            patch[..., 1] = level / 2
            patch[..., 2] = (rows * width + cols) / 128
    return atlas, layout


@pytest.mark.parametrize('nenv', [1, 129])
@pytest.mark.parametrize('limit', [1, 3, 16])
def test_rotated_stripes(dtype, nenv, limit):
    texid = np.zeros((nenv, 1, 5), int)
    uv = np.random.default_rng(45).uniform(.1, .9, (*texid.shape, 2)).astype(dtype)
    dx = np.array([[4, 3], [-3, 4], [1, -6], [0, 0], [22.5, 0]], dtype) / np.array([16, 8], dtype)
    dy = np.array([[2, -1], [1, 2], [3, 1], [0, 4.5], [0, 0]], dtype) / np.array([16, 8], dtype)
    reference_check(*stripes(dtype), texid, uv, np.broadcast_to(dx, uv.shape), np.broadcast_to(dy, uv.shape),
                    np.ones_like(texid, bool), limit=limit)


@pytest.mark.parametrize('modes', [('repeat', 'mirror'), ('clamp', 'repeat'), ('mirror', 'clamp')])
def test_atlas_edges(dtype, modes):
    texid = np.array([[0, 1, 0, 1, 0, 1]])
    uv = np.array([[(1, 0), (0, 1), (-.125, .875), (1.125, -.25), (.99, 1), (-1, 2)]], dtype)
    dx = np.full_like(uv, (.5625, 0))
    dy = np.full_like(uv, (0, .1875))
    dy[:, -2:] = (0, 1)
    reference_check(*stripes(dtype), texid, uv, dx, dy, np.ones_like(texid, bool), modes)


def test_point_line_and_circle(dtype):
    texid = np.zeros(5, int)
    uv = np.full((5, 2), (.375, .625), dtype)
    dx = np.array([[0, 0], [.25, .25], [.125, 0], [0, 0], [.03125, 0]], dtype)
    dy = np.array([[0, 0], [-.125, -.125], [0, .25], [.5, 0], [0, .0625]], dtype)
    rgb = reference_check(*stripes(dtype), texid, uv, dx, dy, np.ones(5, bool))
    np.testing.assert_array_equal(rgb[:, 1], [0, 0, .5, 0, 0])
    np.testing.assert_array_equal(rgb[0], rgb[-1])


@pytest.mark.parametrize('nenv', [1, 129])
def test_constant_and_invalid(dtype, nenv):
    atlas = [np.array([[[255, 127, 1], [0, 0, 0]]], np.uint8)]
    layout = [[(0, 0, 1, 1)], [(0, 1, 1, 1)]]
    texid = np.tile([0, 1, -1, 2, 0, 0, 0, 0], (nenv, 1))
    valid = np.ones(texid.shape, bool)
    valid[:, -1] = False
    uv = np.zeros((*texid.shape, 2), dtype)
    dx, dy = np.full_like(uv, (27, -3)), np.full_like(uv, (.5, 1))
    uv[:, 4, 1], dx[:, 5, 0], dy[:, 6, 1] = np.inf, np.nan, -np.inf
    reference_check(atlas, layout, texid, uv, dx, dy, valid)


def test_default_cap_and_overflow(dtype):
    image = np.zeros((1, 32, 3), dtype)
    image[:, ::2] = 1
    uv = np.full((3, 2), (15.5 / 32, .5), dtype)
    dx = np.array([[1, 0], [np.finfo(dtype).max, 0], [0, 0]], dtype)
    with np.errstate(all='raise'):
        rgb, sampled = sample_texture_anisotropic([image], [[(0, 0, 1, 32)]], np.zeros(3, int), uv, dx,
                                                  np.zeros_like(dx), np.ones(3, bool))
    np.testing.assert_array_equal(sampled, [True, False, True])
    np.testing.assert_array_equal(rgb, [[1] * 3, [0] * 3, [0] * 3])


@pytest.mark.parametrize('limit', [0, 17, 1.5, True])
def test_sample_budget(limit):
    uv = np.zeros((1, 2))
    with pytest.raises(ValueError, match='max_samples'):
        sample_texture_anisotropic(*stripes(float), np.zeros(1, int), uv, uv, uv, np.ones(1, bool), max_samples=limit)


@pytest.fixture(params=[np.float64, np.float32])
def reference_dtype(request):
    return request.param


def check_float(actual, reference, dtype):
    assert actual.dtype == dtype and actual.shape == reference.shape
    error = abs(actual.astype(float) - reference) / (1 + abs(reference))
    assert error.max() <= 16 * np.finfo(dtype).eps


@pytest.mark.parametrize('power', [-80, 0, 80])
def test_texel_axes(reference_dtype, power):
    matrices = np.ldexp(np.array([[[4, -2], [3, 1]], [[1, 3], [-6, 1]], [[0, 0], [2, -5]],
                                  [[-3, 4], [4, 3]], [[0, 0], [0, 0]]], reference_dtype), power)
    major, minor, direction = _axes(matrices[:, :, 0], matrices[:, :, 1])
    left, lengths, _ = np.linalg.svd(matrices.astype(float))
    check_float(np.ldexp(np.stack((major, minor), axis=-1), -power), np.ldexp(lengths, -power), reference_dtype)
    principal = left[:3, :, :1]
    check_float(direction[:3, :, None] * direction[:3, None, :], principal @ principal.transpose(0, 2, 1),
                reference_dtype)
    np.testing.assert_array_equal(direction[3:], 0)


@pytest.mark.parametrize('reflection', [-1, 1])
def test_nearly_circular_axes(reference_dtype, reflection):
    stretch = 1 + 5 * 2.0 ** -(12 if reference_dtype == np.float32 else 27)
    dx = np.array([[3, 4], [4, -3]], reference_dtype) * stretch
    dy = np.array([[-4, 3], [3, 4]], reference_dtype) * reflection
    major, minor, direction = _axes(dx, dy)
    check_float(major, np.full(2, 5 * stretch), reference_dtype)
    check_float(minor, np.full(2, 5.), reference_dtype)
    principal = np.array([[.6, .8], [.8, -.6]])
    check_float(direction[:, :, None] * direction[:, None, :], principal[:, :, None] * principal[:, None, :],
                reference_dtype)


def reference_scene(dtype):
    layout = [[(1, 1, 8, 16), (1, 4, 4, 8), (2, 2, 2, 4)], [(1, 17, 8, 4), (2, 2, 4, 2)]]
    atlas = [np.full((*shape, 3), -100, dtype) for shape in [(10, 22), (7, 13), (5, 7)]]
    for index, chain in enumerate(layout):
        for level, (top, left, height, width) in enumerate(chain):
            row, col = np.indices((height, width))
            patch = atlas[level][top:top + height, left:left + width]
            patch[..., 0] = ((3 * row + col) % 7) / 8 + index
            patch[..., 1] = level / 2
            patch[..., 2] = (row * width + col) / 128
    color = (0, (1, 1), (0, 0), ('repeat', 'mirror'))
    normal = (1, (-2, .5), (.25, -.125), ('mirror', 'repeat'))
    surface = (0, (.5, -2), (-.125, .5), ('clamp', 'repeat'))
    bindings = [(color, normal, surface), (None, surface, normal), (None, None, None)]
    return atlas, layout, bindings, np.arange(27, dtype=dtype).reshape(3, 3, 3)


def neighbors(coord, size, mode):
    position = coord * size - .5
    for index in (math.floor(position), math.floor(position) + 1):
        if mode == 'clamp':
            address = min(size - 1, max(0, index))
        elif mode == 'mirror':
            address = min(index % (2 * size), (-index - 1) % (2 * size))
        else:
            address = index % size
        yield address, 1 - abs(position - index)


def reference_integrate(images, binding, uv, dx, dy, cap):
    _, scale, offset, modes = binding
    size = np.array(images[0].shape[1::-1])
    matrix = np.diag(size * np.asarray(scale, float)) @ np.column_stack((dx, dy))
    left, (major, minor), _ = np.linalg.svd(matrix)
    depth = min(math.log2(max(minor, 1)), len(images) - 1)
    taps = min(cap, max(1, math.ceil(major / max(1, minor))))
    center = uv.astype(float) * scale + offset
    result = np.zeros(3)
    for tap in range(taps):
        distance = (2 * tap - taps + 1) * major / (2 * taps)
        point = center + left[:, 0] * distance / size
        for level in range(math.floor(depth), math.ceil(depth) + 1):
            image = images[level]
            cols = neighbors(point[0], image.shape[1], modes[0])
            rows = neighbors(point[1], image.shape[0], modes[1])
            for (col, horizontal), (row, vertical) in product(cols, rows):
                weight = horizontal * vertical * (1 - abs(level - depth))
                result += image[row, col].astype(float) * weight
    return result / taps


def check_material(scene_data, matid, uv, dx, dy, valid, cap):
    atlas, layout, bindings, constants = scene_data
    images = [[atlas[level][top:top + height, left:left + width].copy()
               for level, (top, left, height, width) in enumerate(chain)] for chain in layout]
    expected = np.zeros((*matid.shape, 3, 3))
    ids = np.full((*matid.shape, 3), -1, np.intp)
    for pixel in np.ndindex(matid.shape):
        material = matid[pixel]
        if not valid[pixel] or not 0 <= material < len(bindings):
            continue
        if not np.isfinite([uv[pixel], dx[pixel], dy[pixel]]).all():
            continue
        expected[pixel] = constants[material]
        for channel, binding in enumerate(bindings[material]):
            if binding is not None:
                ids[pixel][channel] = binding[0]
                expected[pixel][channel] = reference_integrate(images[binding[0]], binding, uv[pixel], dx[pixel],
                                                               dy[pixel], cap)
    values, texid, sampled = sample_material_anisotropic(*scene_data, matid, uv, dx, dy, valid, max_samples=cap)
    np.testing.assert_array_equal(texid, ids, strict=True)
    np.testing.assert_array_equal(sampled, ids >= 0, strict=True)
    np.testing.assert_array_equal(values[~sampled], expected[ids < 0])
    check_float(values, expected, uv.dtype)


@pytest.mark.parametrize('cap', [1, 3, 16])
@pytest.mark.parametrize('nenv', [1, 129])
def test_rotated_channels(reference_dtype, cap, nenv):
    matid = np.zeros((nenv, 1, 4), int)
    matid[:, 0, 3] = 1
    uv = np.random.default_rng(87).uniform(-.25, 1.25, (*matid.shape, 2)).astype(reference_dtype)
    dx = np.array([[4, 3], [-4, 3], [1, -6], [2, 4]], reference_dtype) / np.array([16, 8], reference_dtype)
    dy = np.array([[2, -1], [-2, -1], [3, 1], [3, -1]], reference_dtype) / np.array([16, 8], reference_dtype)
    check_material(reference_scene(reference_dtype), matid, uv, np.broadcast_to(dx, uv.shape),
                   np.broadcast_to(dy, uv.shape), np.ones_like(matid, bool), cap)


def test_local_edges(reference_dtype):
    uv = np.array([[0, 1], [1, 0], [-.125, -.125], [1.125, 1.25], [.99, .01]], reference_dtype)
    dx = np.full_like(uv, (.5625, 0))
    dy = np.full_like(uv, (0, .21875))
    dy[-1] = (0, 1)
    check_material(reference_scene(reference_dtype), np.zeros(5, int), uv, dx, dy, np.ones(5, bool), 5)


@pytest.mark.parametrize('modes', [('repeat', 'mirror'), ('clamp', 'repeat')])
def test_stripes_across_levels(reference_dtype, modes):
    atlas, layout, _, _ = reference_scene(reference_dtype)
    images = []
    for level, (top, left, height, width) in enumerate(layout[0]):
        image = atlas[level][top:top + height, left:left + width]
        row, col = np.indices((height, width))
        image[..., 0] = (row + col) % 3 == 0
        images.append(image.copy())
    uv = np.random.default_rng(96).uniform(-.2, 1.2, (129, 2)).astype(reference_dtype)
    dx = np.full_like(uv, (6 / 16, 8 / 8))
    dy = np.linspace(.375, .625, len(uv), dtype=reference_dtype)[:, None] * np.array([-4 / 16, 3 / 8],
                                                                                     reference_dtype)
    binding = (0, (1, 1), (0, 0), modes)
    expected = np.array([reference_integrate(images, binding, *pixel, 3) for pixel in zip(uv, dx, dy, strict=True)])
    rgb, sampled = sample_texture_anisotropic(atlas, layout, np.zeros(len(uv), int), uv, dx, dy,
                                              np.ones(len(uv), bool), modes=modes, max_samples=3)
    np.testing.assert_array_equal(sampled, np.ones(len(uv), bool), strict=True)
    check_float(rgb, expected, reference_dtype)


def test_tap_overflow(reference_dtype):
    limit = np.finfo(reference_dtype).max
    uv = np.array([[limit, 0], [0, 0]], reference_dtype)
    dx = np.full_like(uv, (limit, 0))
    with np.errstate(all='raise'):
        rgb, sampled = sample_texture_anisotropic([np.ones((1, 1, 3), reference_dtype)], [[(0, 0, 1, 1)]],
                                                  np.zeros(2, int), uv, dx, np.zeros_like(dx), np.ones(2, bool),
                                                  max_samples=2, modes=('repeat', 'mirror'))
    np.testing.assert_array_equal(sampled, [False, True])
    np.testing.assert_array_equal(rgb, [[0, 0, 0], [1, 1, 1]])


def test_missing_and_invalid(reference_dtype):
    matid = np.array([0, 1, 2, -1, 3, 0, 1, 2, 0])
    uv = np.full((9, 2), .25, reference_dtype)
    dx, dy = np.zeros_like(uv), np.zeros_like(uv)
    uv[5, 0], dx[6, 1], dy[7, 0] = np.nan, np.inf, -np.inf
    check_material(reference_scene(reference_dtype), matid, uv, dx, dy, np.arange(9) != 8, 16)


def test_channel_overflow(reference_dtype):
    atlas, layout, bindings, constants = reference_scene(reference_dtype)
    uv = np.array([[.25, .5]], reference_dtype)
    dx = np.array([[np.finfo(reference_dtype).max / 8, 0]], reference_dtype)
    bindings[0] = ((0, (1, 1), (0, 0), ('repeat', 'mirror')),
                   (1, (0, 1), (.125, 0), ('mirror', 'repeat')), None)
    with np.errstate(all='raise'):
        values, ids, sampled = sample_material_anisotropic(atlas, layout, bindings, constants, np.array([0]),
                                                           uv, dx, np.zeros_like(uv), np.array([True]))
    np.testing.assert_array_equal(ids, [[-1, 1, -1]])
    np.testing.assert_array_equal(sampled, [[False, True, False]])
    np.testing.assert_array_equal(values[0, 0], 0)
    np.testing.assert_array_equal(values[0, 1], atlas[0][4:6, 17].mean(axis=0))
    np.testing.assert_array_equal(values[0, 2], constants[0, 2])


@pytest.mark.parametrize('cap', [0, 17, True, 2.5])
def test_invalid_cap(cap):
    uv = np.zeros((1, 2))
    with pytest.raises(ValueError, match='max_samples'):
        sample_material_anisotropic(*reference_scene(float), np.array([0]), uv, uv, uv, np.array([True]),
                                    max_samples=cap)


@pytest.mark.parametrize('cap', [1, 2, 4, 16])
def test_midpoint_budget(reference_dtype, cap):
    image = np.zeros((1, 32, 3), reference_dtype)
    image[0, ::2, 0] = 1
    image[0, 16, 1] = 1
    image[0, 8, 2] = 1
    uv = np.array([[16.5 / 32, .5]], reference_dtype)
    rgb, sampled = sample_texture_anisotropic([image], [[(0, 0, 1, 32)]], np.array([0]), uv,
                                              np.array([[1, 0]], reference_dtype), np.zeros_like(uv),
                                              np.array([True]), max_samples=cap)
    np.testing.assert_array_equal(sampled, [True])
    np.testing.assert_array_equal(rgb, [[cap != 16, cap == 1, .5 if cap == 2 else 0]])


def test_constant_uint8(reference_dtype):
    atlas = [np.array([[[255, 127, 0], [0, 0, 0]]], np.uint8)]
    layout = [[(0, 0, 1, 1)], [(0, 1, 1, 1)]]
    bindings = [[(index, (1, -1), (0, 0), ('repeat', 'mirror')) for index in (0, 1, 0)]]
    uv = np.full((129, 2), -.75, reference_dtype)
    values, ids, sampled = sample_material_anisotropic(atlas, layout, bindings, np.zeros((1, 3, 3), reference_dtype),
                                                       np.zeros(129, int), uv, uv * 32, uv, np.ones(129, bool))
    check_float(values, np.tile(atlas[0][0, [0, 1, 0]] / 255, (129, 1, 1)), reference_dtype)
    np.testing.assert_array_equal(ids, np.tile([0, 1, 0], (129, 1)))
    np.testing.assert_array_equal(sampled, True)
