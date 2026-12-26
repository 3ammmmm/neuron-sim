"""Nearest-neighbour texture sampling: the kernel against the reference, compiled replays, then the reference alone.

The compiled cases replay one scheduled trn2 texture sampler with new runtime bindings.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.texture.texture_sample.reference import sample_texture as reference
from neuron_sim.render.texture.texture_sample.reference import sample_texture
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def kernel_textures():
    row, col = np.indices((2, 5))
    wide = np.stack((row + 1, col + 3, 11 * row - 3 * col), axis=-1).astype(np.float32) / 16
    tall = np.arange(31, 49, dtype=np.uint8).reshape(3, 2, 3)
    return wide, tall


def check(args):
    from neuron_sim.render.texture.texture_sample import kernel

    rgb, sampled = kernel.sample_texture(*args)
    colors, mask = reference(*args)
    np.testing.assert_array_equal(sampled, mask, strict=True)
    np.testing.assert_array_equal(rgb, colors, strict=True)
    return rgb, sampled


@pytest.mark.simulator
@pytest.mark.parametrize(('texid', 'point', 'row', 'col'), [
    (0, (0, 0), 0, 0), (0, (1, 1), 1, 4), (0, (.7, .25), 0, 3),
    (0, (.3, .75), 1, 1), (0, (.4, .5), 1, 2), (0, (-1, .9), 1, 0),
    (0, (1.5, -.25), 0, 4), (1, (.9, 2), 2, 1), (1, (.25, .45), 1, 0),
    (1, (.5, 1 / 3), 1, 1), (1, (.1, 2 / 3), 2, 0),
])
def test_kernel_address(texid, point, row, col):
    table = kernel_textures()
    rgb, sampled = check((table, np.array([texid]), np.array([point], np.float32), np.array([True])))
    expected = table[texid][row, col].astype(np.float32)
    if texid == 1:
        expected /= 255
    np.testing.assert_array_equal(rgb[0], expected, strict=True)
    assert sampled[0]


@pytest.mark.simulator
def test_float32_neighbours():
    edge = np.array([.4, .5], np.float32)
    uv = np.stack([np.nextafter(edge, np.float32(0)), edge, np.nextafter(edge, np.float32(1))])
    wide, tall = kernel_textures()
    rgb, _ = check(((wide, tall), np.zeros(3, np.int32), uv, np.ones(3, bool)))
    np.testing.assert_array_equal(rgb, [wide[0, 1], wide[1, 2], wide[1, 2]])


@pytest.mark.simulator
def test_invalid_and_black():
    wide, tall = kernel_textures()
    wide[0, 0] = np.nan
    tall[0, 0] = 0
    ids = np.array([[-1, -7, 2, 99, 2**32, 0, 0, 1, 0, 1, 0]])
    valid = np.ones_like(ids, bool)
    valid[0, 5] = False
    uv = np.zeros((*ids.shape, 2), np.float32)
    uv[0, 6:9] = [[np.nan, .5], [.2, np.inf], [-np.inf, 0]]
    uv[0, 10] = np.finfo(np.float32).max
    rgb, sampled = check(((wide, tall), ids, uv, valid))
    np.testing.assert_array_equal(sampled, [[False] * 9 + [True, True]])
    np.testing.assert_array_equal(rgb[0, :10], 0)
    np.testing.assert_array_equal(rgb[0, 10], wide[1, 4])


@pytest.mark.simulator
def test_empty_table():
    check(((), np.arange(7), np.ones((7, 2), np.float32), np.ones(7, bool)))


@pytest.mark.simulator
def test_float_table_grouped_tail():
    from neuron_sim.render.texture.texture_sample import kernel

    wide, _ = kernel_textures()
    table = (wide.astype(np.float64) * 1001, wide[:, ::-1] - 7)
    ids = np.arange(259, dtype=np.uint32) % 2
    ids[-1] = np.iinfo(np.uint32).max
    uv = np.tile(np.array([[.9, .75], [.3, .25], [0, 1]], np.float32), (87, 1))[:259]
    args = table, ids, uv, np.ones(259, bool)
    spec, data = kernel.bind(*args)
    result = kernel.build(spec, G=2).simulate(data)
    colors, mask = reference(*args)
    np.testing.assert_array_equal(result.rgb, colors, strict=True)
    np.testing.assert_array_equal(result.sampled, mask, strict=True)


@pytest.mark.simulator
def test_all_byte_codes():
    codes = np.arange(256, dtype=np.uint8)
    image = np.stack((codes, codes[::-1], codes ^ 173), axis=-1).reshape(8, 32, 3)
    row, col = np.indices((8, 32))
    uv = np.stack(((col + .5) / 32, (row + .5) / 8), axis=-1).astype(np.float32)
    check(((image,), np.zeros(row.shape, np.uint64), uv, np.ones(row.shape, bool)))


def batch(nenv):
    env = np.arange(nenv)[:, None, None, None]
    slot = np.arange(6).reshape(1, 2, 1, 3)
    ids = ((env // 3 + slot) % 2).astype(np.int32)
    uv = np.stack((((env + slot) % 5 + .5) / 5, ((2 * env + slot) % 3 + .5) / 3), axis=-1)
    valid = (env + slot) % 7 != 1
    return kernel_textures(), ids, uv.astype(np.float32), valid


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_cameras_tail_and_rebind(nenv):
    from neuron_sim.render.texture.texture_sample import kernel

    table, ids, uv, valid = batch(nenv)
    spec, data = kernel.bind(table, ids, uv, valid)
    built = kernel.build(spec)
    assert len(list(built.batches(data))) == (nenv + 127) // 128
    changed = (table[0] + 2, 255 - table[1])
    for args in [(table, ids, uv, valid), (changed, ids, uv, valid), (changed, 1 - ids, uv[..., ::-1], ~valid)]:
        layout, inputs = kernel.bind(*args)
        assert layout == spec
        actual = built.simulate(inputs)
        rgb, sampled = reference(*args)
        np.testing.assert_array_equal(actual.rgb, rgb, strict=True)
        np.testing.assert_array_equal(actual.sampled, sampled, strict=True)
        if nenv == 129:
            assert not np.array_equal(rgb[128], rgb[0])
            assert not np.array_equal(rgb[128], rgb[127])


@pytest.mark.compiled
def test_compiled_mixed_table(tmp_path):
    from neuron_sim.render.texture.texture_sample import kernel

    args = batch(7)
    _, ids, uv, _ = args
    ids[0, 0, 0] = [-1, 0, 2]
    uv[1, 0, 0] = [[np.inf, .2], [.5, np.nan], [.4, .5]]
    spec, data = kernel.bind(*args)
    built = kernel.build(spec)
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    neff, outputs = compile_trn2(built.function, *next(built.batches(data)), artifacts_dir=str(tmp_path),
                                 simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    rgb, sampled = reference(*args)
    np.testing.assert_array_equal(outputs[0][:7].reshape(rgb.shape), rgb, strict=True)
    np.testing.assert_array_equal(outputs[1][:7].reshape(ids.shape), sampled.astype(np.int32), strict=True)


@pytest.fixture(scope='module')
def compiled(tmp_path_factory, record_testsuite_property):
    from nki import _config

    from neuron_sim.render.texture.texture_sample import kernel as texture_sample

    folder = tmp_path_factory.mktemp('texture')
    compiler = compiled_support.namespace()
    initial = batch(7)
    spec, data = texture_sample.bind(*initial)
    kernel = texture_sample.build(spec, G=1)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *next(kernel.batches(data)),
                                               artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    counts = compiler['instruction_counts'](folder)
    assert counts['GATHER'] > 0
    record_testsuite_property('texture_spec', str((spec, kernel.shapes, kernel.dtypes)))
    record_testsuite_property('texture_build', str((kernel.instructions, kernel.sbuf_peak)))
    record_testsuite_property('texture_trn2', str((resources(folder), counts)))
    check_tiles(initial, [first])

    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(2)]

    def replay(inputs):
        for name, value in zip(kernel.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    def run(*args):
        layout, bound = texture_sample.bind(*args)
        assert layout == spec
        return check_tiles(args, [replay(inputs) for inputs in kernel.batches(bound)])

    return run


def check_tiles(args, tiles):
    expected, mask = sample_texture(*args)
    nenv = len(mask)
    assert len(tiles) == (nenv + 127) // 128
    for rgb, sampled in tiles:
        assert rgb.shape == (128, 1, 6, 3)
        assert sampled.shape == (128, 1, 6, 1)
    colors, bits = (np.concatenate(parts)[:nenv] for parts in zip(*tiles, strict=True))
    colors = colors.reshape(expected.shape)
    bits = bits.reshape(mask.shape)
    np.testing.assert_array_equal(colors, expected, strict=True)
    np.testing.assert_array_equal(bits, mask.astype(np.int32), strict=True)
    return colors, bits


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_rebind_one_field_at_a_time(compiled, nenv):
    table, ids, uv, valid = batch(nenv)
    changed = (table[0] + 2, 255 - table[1])
    moved = 1 - uv
    previous, mask = compiled(table, ids, uv, valid)
    for textures, indices, points in [(changed, ids, uv), (changed, ids, moved), (changed, 1 - ids, moved)]:
        current, sampled = compiled(textures, indices, points, valid)
        np.testing.assert_array_equal(sampled, mask)
        for index in (0, 1):
            selected = valid & (ids == index)
            assert np.any(current[selected] != previous[selected])
        previous = current


@pytest.mark.compiled
def test_tail_isolation(compiled):
    table, ids, uv, valid = batch(129)
    before, mask = compiled(table, ids, uv, valid)
    moved = uv.copy()
    moved[128] = (1, 0)
    after, sampled = compiled(table, ids, moved, valid)
    np.testing.assert_array_equal(sampled, mask)
    np.testing.assert_array_equal(after[:128], before[:128])
    assert not np.array_equal(after[128], before[128])
    for colors in (before, after):
        assert not np.array_equal(colors[128], colors[0])
        assert not np.array_equal(colors[128], colors[127])


@pytest.mark.compiled
@pytest.mark.parametrize('index,points,pixels', [
    (0, [(0, 0), (1, 1), (.4, .5), (.7, .25), (-1, .75), (2, -.1)],
     [(0, 0), (1, 4), (1, 2), (0, 3), (1, 0), (0, 4)]),
    (1, [(.25, .1), (.75, .1), (.1, 1/3), (.5, 1/3), (-1, 2/3), (1, 2)],
     [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]),
])
def test_encoded_pixels(compiled, index, points, pixels):
    row, col = np.indices((2, 5))
    wide = np.stack((10 + row, 20 + col, 7 * row - col), axis=-1).astype(np.float32)
    row, col = np.indices((3, 2))
    tall = np.stack((80 + row, 90 + col, 200 - 11 * row + col), axis=-1).astype(np.uint8)
    ids = np.full((1, 6), index, np.int32)
    rgb, sampled = compiled((wide, tall), ids, np.array([points], np.float32), np.ones_like(ids, bool))
    np.testing.assert_array_equal(sampled, 1)
    for color, (row, col) in zip(rgb[0], pixels, strict=True):
        if index == 0:
            expected = np.array([10 + row, 20 + col, 7 * row - col], np.float32)
        else:
            expected = np.array([80 + row, 90 + col, 200 - 11 * row + col], np.float32) / 255
        np.testing.assert_array_equal(color, expected, strict=True)


@pytest.mark.compiled
def test_float32_boundary(compiled):
    table, _, _, _ = batch(1)
    edge = np.array([.4, .5], np.float32)
    points = [np.nextafter(edge, np.float32(0)), edge, np.nextafter(edge, np.float32(1))]
    ids = np.zeros((1, 6), np.int32)
    rgb, _ = compiled(table, ids, np.array([points * 2]), np.ones_like(ids, bool))
    np.testing.assert_array_equal(rgb[0, :3], table[0][[0, 1, 1], [1, 2, 2]], strict=True)


@pytest.mark.compiled
def test_invalid_and_valid_black(compiled):
    table, _, _, _ = batch(1)
    table[1][0, 0] = 0
    ids = np.array([[-1, 2, 0, 1, 0, 1]], np.int32)
    uv = np.zeros((1, 6, 2), np.float32)
    uv[0, 2, 0] = np.nan
    uv[0, 3, 1] = np.inf
    valid = np.ones_like(ids, bool)
    valid[0, 4] = False
    rgb, sampled = compiled(table, ids, uv, valid)
    np.testing.assert_array_equal(rgb, 0)
    np.testing.assert_array_equal(sampled, [[0, 0, 0, 0, 0, 1]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture
def textures(dtype):
    wide = np.arange(1, 25, dtype=dtype).reshape(2, 4, 3) / 64
    tall = np.arange(25, 43, dtype=dtype).reshape(3, 2, 3) / 64
    return wide, tall


@pytest.mark.parametrize(('point', 'row', 'col'), [
    ((0, 0), 0, 0), ((1, 1), 1, 3),
    ((.125, .25), 0, 0), ((.875, .75), 1, 3),
    ((.625, .25), 0, 2), ((.25, .625), 1, 1),
    ((.499, .499), 0, 1), ((.5, .5), 1, 2),
    ((-2, .75), 1, 0), ((4, .25), 0, 3),
    ((.375, -3), 0, 1), ((.625, 2), 1, 2),
])
def test_address(textures, dtype, point, row, col):
    rgb, sampled = sample_texture(textures, np.array([0]), np.array([point], dtype), np.array([True]))
    np.testing.assert_array_equal(sampled, [True], strict=True)
    np.testing.assert_array_equal(rgb, textures[0][None, row, col], strict=True)


def test_switch_sizes_and_cameras(textures, dtype):
    wide, tall = textures
    texid = np.array([[[[0, 1, 0]], [[1, 0, 1]]]], np.int32)
    uv = np.broadcast_to(np.array([[.875, .45], [.125, .8], [.375, .125]], dtype), (*texid.shape, 2))
    valid = np.ones(texid.shape, bool)
    rgb, sampled = sample_texture(textures, texid, uv, valid)
    expected = np.array([[[[wide[0, 3], tall[2, 0], wide[0, 1]]],
                          [[tall[1, 1], wide[1, 0], tall[0, 0]]]]])
    np.testing.assert_array_equal(rgb, expected, strict=True)
    np.testing.assert_array_equal(sampled, valid, strict=True)


def test_missing_and_masked(textures, dtype):
    texid = np.array([[-1, -2, 2, 99, 0, 1, 0, 1]])
    valid = np.ones(texid.shape, bool)
    valid[0, 4] = False
    uv = np.zeros((*texid.shape, 2), dtype)
    uv[0, 5, 0] = np.nan
    uv[0, 6, 1] = np.inf
    with np.errstate(all='raise'):
        rgb, sampled = sample_texture(textures, texid, uv, valid)
    expected = np.zeros((1, 8, 3), dtype)
    expected[0, 7] = textures[1][0, 0]
    np.testing.assert_array_equal(rgb, expected, strict=True)
    np.testing.assert_array_equal(sampled, [[False] * 7 + [True]], strict=True)


def test_no_textures(dtype):
    rgb, sampled = sample_texture((), np.array([-1, 0]), np.ones((2, 2), dtype), np.ones(2, bool))
    np.testing.assert_array_equal(rgb, np.zeros((2, 3), dtype), strict=True)
    np.testing.assert_array_equal(sampled, [False, False], strict=True)


def test_byte_rgb_and_valid_black(dtype):
    texture = np.array([[[0, 0, 0], [255, 64, 3]]], np.uint8)
    uv = np.array([[0, 1], [1, 1]], dtype)
    rgb, sampled = sample_texture([texture], np.zeros(2, int), uv, np.ones(2, bool))
    np.testing.assert_array_equal(rgb, np.array([[0, 0, 0], [1, 64 / 255, 3 / 255]], dtype), strict=True)
    np.testing.assert_array_equal(sampled, [True, True], strict=True)


def test_environment_129(textures, dtype):
    wide, tall = textures
    texid = np.tile([0, 1], (129, 1))
    uv = np.zeros((129, 2, 2), dtype)
    uv[127] = [[.375, .25], [.75, .5]]
    uv[128] = [[.625, .75], [.25, .875]]
    valid = np.ones(texid.shape, bool)
    valid[127, 1] = False
    expected = np.tile([wide[0, 0], tall[0, 0]], (129, 1, 1))
    expected[127] = [wide[0, 1], np.zeros(3, dtype)]
    expected[128] = [wide[1, 2], tall[2, 0]]
    rgb, sampled = sample_texture(textures, texid, uv, valid)
    np.testing.assert_array_equal(rgb, expected, strict=True)
    np.testing.assert_array_equal(sampled, valid, strict=True)
