"""Compare both physical execution paths with the float32 environment-lighting reference."""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.lighting.render_env_specular.reference import render_env_specular
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected):
    reference = np.asarray(expected, np.float64)
    assert actual.shape == reference.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(reference))
    ratio = np.abs(actual.astype(np.float64) - reference) / bound
    assert np.all(ratio <= 1), ratio.max()


def scene(dtype, *shape):
    normal = np.zeros((*shape, 3), dtype)
    normal[..., 2] = 1
    return dict(normal=normal, view=normal.copy(), roughness=np.zeros(shape, dtype),
                metallic=np.ones(shape, dtype), base_rgb=np.ones_like(normal), valid=np.ones(shape, bool),
                levels=[np.ones((6, 1, 1, 3), dtype)])


def test_constant_energy(dtype):
    args = scene(dtype, 1, 5)
    args['metallic'][:] = [-1, 0, .5, 1, 2]
    args['base_rgb'][:] = [.25, .5, .75]
    args['base_rgb'][0, -1] = [-1, .5, 2]
    args['levels'][0][:] = [2, 1, .5]
    result = render_env_specular(**args)
    check(result.specular, [[[.08, .04, .02], [.08, .04, .02], [.29, .27, .1975], [.5, .5, .375], [0, .5, .5]]])
    check(result.diffuse_weight, [[[.96]*3, [.96]*3, [.4275, .365, .3025], [0]*3, [0]*3]])
    np.testing.assert_array_equal(result.diffuse_weight[0, 3:], 0)
    np.testing.assert_array_equal(result.lod, 0)
    assert result.sampled.all()


def test_grazing(dtype):
    args = scene(dtype, 3)
    args['metallic'][:] = 0
    args['normal'] *= 7
    args['view'][:] = [[3, 0, 4], [0, -3, 0], [0, 0, -2]]
    result = render_env_specular(**args)
    check(result.reflected, [[-.6, 0, .8], [0, 1, 0], [0, 0, -1]])
    check(result.specular, [[.0403072]*3, [1]*3, [1]*3])
    check(result.diffuse_weight, [[.9596928]*3, [0]*3, [0]*3])
    np.testing.assert_array_equal(result.specular[1:], 1)
    np.testing.assert_array_equal(result.diffuse_weight[1:], 0)


def test_six_faces_direction_encoded(dtype):
    args = scene(dtype, 1, 6)
    args['normal'][0] = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
    args['view'][0] = [[4, -1, 2], [-4, -1, -2], [-2, 4, 1], [-2, -4, -1], [-2, -1, 4], [2, -1, -4]]
    face, row, col = np.indices((6, 4, 4))
    args['levels'] = [np.stack((face, col, row), axis=-1).astype(dtype)]
    result = render_env_specular(**args)
    np.testing.assert_array_equal(result.specular[0], [[side, 2.5, 1] for side in range(6)])
    assert result.sampled.all()


def test_edges_and_ties(dtype):
    args = scene(dtype, 3)
    args['view'][:] = [[-1, -1, -1], [0, 1, 1], [1, 0, 1]]
    face, row, col = np.indices((6, 2, 2))
    args['levels'] = [np.stack((face, col, row), axis=-1).astype(dtype)]
    np.testing.assert_array_equal(render_env_specular(**args).specular, [[0, 1, 0], [3, .5, 0], [1, 1, .5]])


def test_level_order_and_blending(dtype):
    args = scene(dtype, 7)
    args['roughness'][:] = [-1, 0, .125, .5, .875, 1, 2]
    args['levels'] = [np.full((6, size, size, 3), rgb, dtype) for size, rgb in zip((5, 2, 1), np.eye(3), strict=True)]
    result = render_env_specular(**args)
    np.testing.assert_array_equal(result.lod, [0, 0, .25, 1, 1.75, 2, 2])
    np.testing.assert_array_equal(result.specular, [[1, 0, 0], [1, 0, 0], [.75, .25, 0], [0, 1, 0],
                                                    [0, .25, .75], [0, 0, 1], [0, 0, 1]])


@pytest.mark.parametrize('levels', [None, ()])
def test_missing_map(dtype, levels):
    args = scene(dtype, 2)
    args['levels'] = levels
    args['metallic'][0] = 0
    result = render_env_specular(**args)
    np.testing.assert_array_equal(result.specular, 0)
    np.testing.assert_array_equal(result.sampled, False)
    np.testing.assert_array_equal(result.lod, 0)
    np.testing.assert_array_equal(result.reflected, args['normal'])
    check(result.diffuse_weight, [[.96]*3, [0]*3])


def test_reference_black_and_bad_levels(dtype):
    args = scene(dtype, 3)
    args['roughness'][:] = [0, .5, 1]
    args['metallic'][:] = 0
    args['levels'] = [np.zeros((6, 2, 2, 3), np.uint8), np.full((6, 1, 1, 3), np.nan, dtype)]
    result = render_env_specular(**args)
    np.testing.assert_array_equal(result.sampled, [True, False, False])
    np.testing.assert_array_equal(result.specular, 0)
    check(result.diffuse_weight, np.full((3, 3), .96))


def test_invalid_pixels(dtype):
    args = scene(dtype, 1, 9)
    args['valid'][0, 0] = False
    args['normal'][0, 1] = 0
    args['normal'][0, 2, 0] = np.nan
    args['view'][0, 3] = 0
    args['view'][0, 4, 2] = np.inf
    args['base_rgb'][0, 5, 1] = np.inf
    args['roughness'][0, 6] = np.nan
    args['metallic'][0, 7] = -np.inf
    args['metallic'][0, :7] = 0
    args['levels'] *= 2
    args['roughness'] += .5
    with np.errstate(all='raise'):
        result = render_env_specular(**args)
    for field in result:
        np.testing.assert_array_equal(field[0, :8], 0)
    assert result.sampled[0, 8]
    np.testing.assert_array_equal(result.specular[0, 8], 1)


def scalar_pixel(normal, view, roughness, metallic, base, levels):
    axis = normal / math.hypot(*normal)
    eye = view / math.hypot(*view)
    ray = (2 * np.outer(axis, axis) - np.eye(3)) @ eye
    east, north, up = ray / max(abs(ray))
    side = [east, -east, north, -north, up, -up].index(1)
    across, down = [(-up, -north), (up, -north), (east, up), (east, -up), (east, -north), (-east, -north)][side]
    lod = roughness * (len(levels) - 1)
    light = np.zeros(3)
    for index, cube in enumerate(levels):
        size = cube.shape[1]
        for row, col in np.ndindex(size, size):
            weight = max(0, 1 - abs(index - lod))
            for coord, pixel in ((across, col), (down, row)):
                center = min(size - 1, max(0, (coord + 1) * size / 2 - .5))
                weight *= max(0, 1 - abs(center - pixel))
            light += weight * cube[side, row, col].astype(float) / (255 if cube.dtype == np.uint8 else 1)
    transmission = (.96 + metallic * (.04 - base)) * (1 - (1 - min(1, max(0, axis @ eye))) ** 5)
    return ray, lod, light * (1 - transmission), transmission * (1 - metallic)


def test_scalar_replay_129(dtype):
    rng = np.random.default_rng(93)
    shape = (129, 2, 2)
    args = scene(dtype, *shape)
    args['levels'] = [rng.random((6, 5, 5, 3)).astype(dtype), rng.integers(256, size=(6, 2, 2, 3), dtype=np.uint8),
                      rng.random((6, 1, 1, 3)).astype(dtype)]
    fields = ['normal', 'view', 'roughness', 'metallic', 'base_rgb']
    for _ in range(2):
        for name in fields:
            field = args[name]
            field[:] = rng.normal(size=field.shape) if name in ('normal', 'view') else rng.random(field.shape)
        result = render_env_specular(**args)
        reference = [scalar_pixel(*(args[name][pixel].astype(np.float64) for name in fields), args['levels'])
                     for pixel in np.ndindex(shape)]
        assert result.sampled.dtype == np.bool_ and result.sampled.shape == shape and result.sampled.all()
        for actual, expected in zip(result[:-1], zip(*reference, strict=True), strict=True):
            assert actual.dtype == dtype
            check(actual, np.asarray(expected).reshape(*shape, *np.shape(expected[0])))


def test_input_contract(dtype):
    args = scene(dtype, 1, 2)
    for change in [dict(levels=[np.zeros((5, 2, 2, 3))]), dict(levels=[np.zeros((6, 1, 2, 3))]),
                   dict(roughness=np.zeros(2, dtype)), dict(view=np.zeros((1, 2, 4), dtype))]:
        with pytest.raises(ValueError):
            render_env_specular(**(args | change))
    for change in [dict(levels=[np.zeros((6, 1, 1, 3), int)]), dict(valid=np.ones((1, 2), int)),
                   dict(metallic=np.zeros((1, 2), np.float16))]:
        with pytest.raises(TypeError):
            render_env_specular(**(args | change))


def frame(nenv):
    shape = (nenv, 9)
    normal = np.zeros((*shape, 3), np.float32)
    normal[..., 2] = 1
    face, row, col = np.indices((6, 4, 4))
    levels = [np.stack((face, col, row), -1).astype(np.float32),
              np.arange(72, dtype=np.uint8).reshape(6, 2, 2, 3), np.ones((6, 1, 1, 3), np.float32)]
    return dict(normal=normal, view=normal.copy(), roughness=np.zeros(shape, np.float32),
                metallic=np.ones(shape, np.float32), base_rgb=np.ones_like(normal), valid=np.ones(shape, bool),
                levels=levels)


def compiled(kernel, batch, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled_support.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *batch, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(*inputs):
        for name, value in zip(kernel.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return first, replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.lighting.render_env_specular import kernel as lighting

    programs = {}

    def compare(args):
        model, data = lighting.bind(**args)
        kernel, launch = programs.get(model, (None, None))
        if kernel is None:
            kernel = lighting.build(model)
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
            if request.param == 'nki':
                launch = kernel.simulate_batch
        outputs = []
        for batch in kernel.batches(data):
            if launch is None:
                first, launch = compiled(kernel, batch, tmp_path_factory.mktemp('specular'))
                outputs.append(first)
            else:
                outputs.append(launch(*batch))
        programs[model] = kernel, launch
        assert len(outputs) == (data.nenv + 127) // 128
        expected = render_env_specular(**args)
        actual = []
        for name, parts, reference in zip(kernel.writes, zip(*outputs, strict=True), expected, strict=True):
            width = 1 if name in ('lod', 'sampled') else 3
            assert all(part.shape == (128, 1, model.samples, width) for part in parts)
            value = np.concatenate(parts)[:data.nenv].reshape(reference.shape)
            actual.append(value)
            if name == 'sampled':
                np.testing.assert_array_equal(value, reference.astype(np.int32), strict=True)
                continue
            assert value.dtype == reference.dtype == np.float32
            target = reference.astype(np.float64)
            ratio = abs(value - target) / (16 * np.finfo(np.float32).eps * (1 + abs(target)))
            assert ratio.max() <= 1
            if name == 'lod':
                np.testing.assert_array_equal(value, reference)
            if name == 'specular':
                np.testing.assert_array_equal(value[~expected.sampled], 0)
            inactive = ~expected.reflected.any(axis=-1)
            np.testing.assert_array_equal(value[inactive], 0)
        return lighting.EnvSpecular(*actual)

    return compare


def test_direction_and_ties(run):
    args = frame(1)
    args['normal'][0, :6] = np.repeat(np.eye(3), 2, axis=0) * np.tile([[1], [-1]], (3, 1))
    args['view'][0] = [[4, -1, 2], [-4, -1, -2], [-2, 4, 1], [-2, -4, -1], [-2, -1, 4], [2, -1, -4],
                       [-1, -1, -1], [0, 1, 1], [1, 0, 1]]
    result = run(args)
    np.testing.assert_array_equal(result.specular[0, :, 0], [0, 1, 2, 3, 4, 5, 0, 3, 1])


def test_lod_and_runtime_map(run):
    args = frame(7)
    args['roughness'][:] = [-1, 0, .125, .375, .5, .625, .875, 1, 2]
    before = run(args)
    args['levels'][1][:] = 255
    after = run(args)
    np.testing.assert_array_equal(after.specular[:, [0, 1, 7, 8]], before.specular[:, [0, 1, 7, 8]])
    assert np.all(after.specular[:, 2:7] > before.specular[:, 2:7])


def test_material_switch(run):
    args = frame(7)
    args['base_rgb'][:] = [-1, .5, 2]
    args['metallic'][:] = [-1, 0, .25, .5, .75, 1, 2, 0, 1]
    args['view'][:, -2:] = [[3, 0, 0], [0, 0, -3]]
    before = run(args)
    np.testing.assert_array_equal(before.diffuse_weight[:, 5:], 0)
    args['metallic'][:] = 1 - args['metallic']
    assert np.all(run(args).diffuse_weight[:, 0] != before.diffuse_weight[:, 0])


def test_invalid_inputs(run):
    args = frame(7)
    args['valid'][:, 0] = False
    args['normal'][:, 1] = 0
    args['normal'][:, 2, 1] = np.nan
    args['view'][:, 3] = 0
    args['view'][:, 4, 2] = np.inf
    args['roughness'][:, 5] = np.nan
    args['metallic'][:, 6] = -np.inf
    args['base_rgb'][:, 7, 0] = np.inf
    np.testing.assert_array_equal(run(args).sampled[:, :8], 0)


def test_kernel_black_and_bad_levels(run):
    args = frame(1)
    args['levels'][0].fill(0)
    args['levels'][2][..., 1] = np.nan
    args['roughness'][:, 1:4] = [.5, .75, 1]
    args['metallic'].fill(0)
    result = run(args)
    np.testing.assert_array_equal(result.sampled[0, :4], [1, 1, 0, 0])
    np.testing.assert_array_equal(result.specular[0, 0], 0)


def test_no_map(run):
    args = frame(7)
    args['levels'] = None
    args['metallic'].fill(0)
    args['roughness'].fill(.75)
    result = run(args)
    assert not result.sampled.any() and result.diffuse_weight.all()


def test_axis_scale(run):
    args = frame(7)
    args['normal'] *= np.array([1, 2, 7, 1e-30, 1e30, .125, 13, .5, 3], np.float32)[None, :, None]
    args['view'][:] = args['normal']
    result = run(args)
    np.testing.assert_array_equal(result.reflected, np.broadcast_to([0, 0, 1], result.reflected.shape))


def test_single_level(run):
    args = frame(1)
    args['levels'] = args['levels'][:1]
    args['roughness'][:] = np.linspace(0, 1, 9)
    args['view'][0, :, 0] = np.linspace(-.9, .9, 9)
    result = run(args)
    np.testing.assert_array_equal(result.lod, 0)
    assert result.sampled.all() and np.all(np.diff(result.specular[0, :, 1]) < 0)


def test_change_normal(run):
    args = frame(7)
    before = run(args)
    args['normal'][:, 1::2] = [1, 0, 1]
    after = run(args)
    np.testing.assert_array_equal(after.specular[:, ::2], before.specular[:, ::2])
    np.testing.assert_array_equal(after.specular[:, 1::2, 0], 0)
    np.testing.assert_array_equal(before.specular[:, 1::2, 0], 4)


@pytest.mark.simulator
def test_permuted_grid(run):
    from neuron_sim.render.lighting.render_env_specular import kernel as lighting

    args = frame(7)
    args['view'][:, :, 0] = np.linspace(-1, 1, 7)[:, None]
    args['roughness'][:] = np.linspace(0, 1, 9)
    for name in lighting.BINDING.reads[:-1]:
        field = args[name]
        args[name] = field.reshape(7, 3, 3, *field.shape[2:])
    before = run(args)
    order = [5, 1, 3, 0, 6, 2, 4]
    for name in lighting.BINDING.reads[:-1]:
        args[name] = args[name][order]
    for old, new in zip(before, run(args), strict=True):
        np.testing.assert_array_equal(old[order], new)


def test_hdr_grazing(run):
    args = frame(1)
    args['levels'][0][:] = [-2, .5, 8]
    args['view'][:, :, 0] = 1
    args['view'][:, :, 2] = np.linspace(-1, 1, 9)
    args['metallic'].fill(0)
    result = run(args)
    np.testing.assert_array_equal(result.specular[0, :5], np.tile([-2, .5, 8], (5, 1)))
    np.testing.assert_array_equal(result.diffuse_weight[0, :5], 0)


def test_dynamic_tail(run):
    args = frame(129)
    rng = np.random.default_rng(193)
    for cube in args['levels'][::2]:
        cube[:] = rng.random(cube.shape)
    for name in ('normal', 'view', 'base_rgb', 'metallic', 'roughness'):
        field = args[name]
        field[:] = rng.normal(size=field.shape) if name in ('normal', 'view') else rng.random(field.shape)
    before = run(args)
    args['view'][128] *= -1
    args['roughness'][128] = 1 - args['roughness'][128]
    after = run(args)
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old[:128], new[:128])
    assert not np.array_equal(before.specular[128], after.specular[128])
