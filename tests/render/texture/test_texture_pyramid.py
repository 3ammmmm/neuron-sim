"""Exercise every packed level and physical validity bit.

Compile for trn2, then replay the scheduled program with fresh atlas contents.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.texture.texture_mip_sample.reference import sample_texture_mip
from neuron_sim.render.texture.texture_pyramid.reference import build_texture_pyramid
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources
from tests.support.fixtures import assert_fields

REGIONS = ((1, 1, 5, 9), (1, 10, 4, 1), (6, 1, 1, 9), (7, 1, 2, 8), (8, 12, 1, 1))


def images(nenv):
    atlas = np.full((nenv, 10, 14, 3), np.nan, np.float32)
    rng = np.random.default_rng(126)
    for top, left, height, width in REGIONS:
        atlas[:, top:top + height, left:left + width] = rng.standard_normal((nenv, height, width, 3), np.float32)
    return atlas


def check(model, atlas, regions, outputs, groups=1):
    nenv = len(atlas)
    assert len(outputs) == (nenv + 128 * groups - 1) // (128 * groups)
    references = [build_texture_pyramid(image, regions) for image in atlas]
    layout, _, addresses, packed = references[0]
    assert (model.layout, model.addresses, model.count) == (layout, addresses, len(packed))
    expected = np.stack([result[3] for result in references])
    for colors, bits in outputs:
        assert colors.shape == (128, groups, model.capacity, 3) and colors.dtype == np.float32
        assert bits.shape == (128, groups, model.capacity, 1) and bits.dtype == np.int32
        mask = (np.arange(model.capacity) < len(packed)).astype(np.int32)
        np.testing.assert_array_equal(bits[..., 0], np.broadcast_to(mask, bits.shape[:-1]), strict=True)
        np.testing.assert_array_equal(colors[..., len(packed):, :], 0)
    actual = np.concatenate([colors for colors, _ in outputs]).reshape(-1, model.capacity, 3)[:nenv, :len(packed)]
    for sizes, offsets in zip(layout, addresses, strict=True):
        height, width = sizes[0]
        base = slice(offsets[0], offsets[0] + height * width)
        np.testing.assert_array_equal(actual[:, base], expected[:, base], strict=True)
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    np.testing.assert_array_equal(actual[~finite], expected[~finite], strict=True)
    np.testing.assert_array_equal(actual[expected == 0], 0)
    if expected.size:
        ratio = np.zeros_like(expected, dtype=np.float64)
        target = expected[finite].astype(np.float64)
        ratio[finite] = np.abs(actual[finite] - target) / (1 + np.abs(target))
        env, texel, channel = np.unravel_index(ratio.argmax(), ratio.shape)
        report = f'E={nenv} max_ratio={ratio.max():.10g} env={env} texel={texel} channel={channel}'
        assert ratio.max() <= 16 * np.finfo(np.float32).eps, report
    return actual


def runner(model, kernel, launch, regions=REGIONS):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.texture.texture_pyramid import kernel as texture_pyramid

    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions['DMA'] == 3

    def run(atlas, *, poison_padding=False):
        spec, data = texture_pyramid.bind(atlas, regions)
        assert spec == model
        batches = []
        for index, (pixels,) in enumerate(kernel.batches(data)):
            start = index * 128 * kernel.G
            rows = np.arange(start, start + 128 * kernel.G)
            rows[rows >= data.nenv] = 0
            np.testing.assert_array_equal(pixels, data.atlas[rows].reshape(pixels.shape), strict=True)
            if poison_padding:
                pixels.reshape(len(rows), -1)[data.nenv - start:] = np.nan
            batches.append(launch(pixels))
        return check(model, data.atlas, regions, batches, kernel.G)

    return run


def simulation(atlas, regions, groups=1):
    from neuron_sim.render.texture.texture_pyramid import kernel as texture_pyramid

    model, _ = texture_pyramid.bind(atlas, regions)
    kernel = texture_pyramid.build(model, G=groups)
    return runner(model, kernel, kernel.simulate_batch, regions)


def updates(run, nenv, texture):
    atlas = images(nenv)
    original = run(atlas)
    top, left, height, width = REGIONS[texture]
    _, _, offsets, _ = build_texture_pyramid(atlas[0], REGIONS)
    first, last = offsets[texture][0], offsets[texture][-1]
    for value in (47., -23.):
        atlas[-1, top + height - 1, left + width - 1] = value
        changed = run(atlas)
        np.testing.assert_array_equal(changed[:-1], original[:-1])
        np.testing.assert_array_equal(changed[-1, :first], original[-1, :first])
        np.testing.assert_array_equal(changed[-1, last + 1:], original[-1, last + 1:])
        assert np.all(changed[-1, last] != original[-1, last])
        original = changed


def specials(run, value):
    atlas = images(7)
    atlas[3, 5, 9, 1] = value
    actual = run(atlas)
    assert np.isfinite(actual).all(axis=(1, 2)).tolist() == [True, True, True, False, True, True, True]


def corner_chain(run):
    atlas = np.zeros_like(images(129))
    atlas[-1, 5, 9, 0] = 45
    actual = run(atlas, poison_padding=True)
    expected = np.zeros((129, 103, 3), np.float32)
    expected[-1, [44, 52, 54, 55], 0] = (45, 8, 2, 1)
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.simulator
def test_hand_computed_chain():
    corner_chain(simulation(images(1), REGIONS))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('texture', range(len(REGIONS)))
def test_updates(nenv, texture):
    updates(simulation(images(1), REGIONS), nenv, texture)


@pytest.mark.simulator
@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_nonfinite(value):
    specials(simulation(images(1), REGIONS), value)


@pytest.mark.simulator
@pytest.mark.parametrize('height,width', [(1, 1), (1, 13), (7, 1), (6, 8), (11, 5), (9, 11)])
def test_corner_impulse(height, width):
    atlas = np.zeros((height, width, 3), np.float32)
    atlas[-1, -1] = (height * width, -1, 0)
    regions = [(0, 0, height, width)]
    actual = simulation(atlas, regions)(atlas)
    assert actual[0, -1, 0] > 0 and actual[0, -1, 1] < 0


@pytest.mark.simulator
def test_empty_regions():
    atlas = images(1)
    assert simulation(atlas, ())(atlas).shape == (1, 0, 3)


@pytest.mark.simulator
def test_grouped_tail():
    atlas = images(257)
    simulation(atlas, REGIONS, 2)(atlas)


@pytest.mark.simulator
@pytest.mark.parametrize('region', [(-1, 1, 2, 2), (1, -1, 2, 2), (1, 1, 0, 2), (9, 1, 2, 2), (1, 13, 2, 2)])
def test_invalid_region(region):
    from neuron_sim.render.texture.texture_pyramid import kernel as texture_pyramid

    with pytest.raises(ValueError, match='region'):
        texture_pyramid.bind(images(1), [region])


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.texture.texture_pyramid import kernel as texture_pyramid

    folder = tmp_path_factory.mktemp('pyramid')
    compiler = compiled_support.namespace()
    atlas = images(7)
    model, data = texture_pyramid.bind(atlas, REGIONS)
    kernel = texture_pyramid.build(model)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, outputs = compiler['compile_trn2'](kernel.function, *next(kernel.batches(data)),
                                                artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert report['instructions']['Vector'] > 0
    check(model, atlas, REGIONS, [outputs])

    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(2)]

    def replay(pixels):
        np.save(work / 'atlas.npy', pixels)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return runner(model, kernel, replay)


@pytest.mark.compiled
def test_compiled_hand_computed_chain(compiled):
    corner_chain(compiled)


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('texture', range(len(REGIONS)))
def test_compiled_updates(compiled, nenv, texture):
    updates(compiled, nenv, texture)


@pytest.mark.compiled
@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_compiled_nonfinite(compiled, value):
    specials(compiled, value)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def integrate(image, height, width):
    """Subdivide each texel into equal tiles on a common integer grid."""
    rows, cols = image.shape[:2]
    grid = image.repeat(height, axis=0).repeat(width, axis=1)
    return grid.reshape(height, rows, width, cols, 3).mean(axis=(1, 3))


def check_colors(actual, expected, dtype):
    assert_fields({'raster_rgb': actual}, {'raster_rgb': expected}, 'raster', dtype=dtype)


@pytest.mark.parametrize('sizes', [
    ((1, 1),), ((1, 9), (1, 4), (1, 2), (1, 1)), ((7, 1), (3, 1), (1, 1)),
    ((3, 3), (1, 1)), ((4, 8), (2, 4), (1, 2), (1, 1)),
    ((9, 5), (4, 2), (2, 1), (1, 1)), ((6, 15), (3, 7), (1, 3), (1, 1)),
    ((11, 13), (5, 6), (2, 3), (1, 1)),
])
def test_gradient(dtype, sizes):
    height, width = sizes[0]
    row, col = np.indices((height, width))
    atlas = np.stack((row / 7, -col / 3, (row + col**2) % 7), axis=-1).astype(dtype)
    original = atlas.copy()
    layout, textures, addresses, rgb = build_texture_pyramid(atlas, [(0, 0, height, width)])
    assert layout == (sizes,)
    expected = original.astype(np.float64)
    start = 0
    for size, level, address in zip(sizes, textures[0], addresses[0], strict=True):
        assert address == start
        assert level.ctypes.data == rgb[start].ctypes.data
        assert level.flags.c_contiguous
        expected = integrate(expected, *size)
        check_colors(level, expected, dtype)
        start += size[0] * size[1]
    assert rgb.shape == (start, 3)
    check_colors(textures[0][-1][0, 0], original.mean((0, 1), dtype=np.float64), dtype)
    np.testing.assert_array_equal(atlas, original, strict=True)


@pytest.mark.parametrize(('row', 'col'), [(4, 0), (0, 10), (4, 10), (2, 4), (1, 7)])
def test_impulse(dtype, row, col):
    atlas = np.zeros((5, 11, 3), dtype)
    atlas[row, col] = [55, -11, 1]
    layout, textures, addresses, rgb = build_texture_pyramid(atlas, [(0, 0, 5, 11)])
    assert layout == (((5, 11), (2, 5), (1, 2), (1, 1)),)
    assert addresses == ((0, 55, 65, 67),)
    first = integrate(atlas.astype(np.float64), 2, 5)
    second = integrate(first, 1, 2)
    check_colors(textures[0][1], first, dtype)
    check_colors(textures[0][2], second, dtype)
    check_colors(rgb[-1], [1., -.2, 1 / 55], dtype)


def test_adjacent_regions(dtype):
    atlas = np.full((9, 11, 3), np.nan, dtype)
    colors = np.eye(3, dtype=dtype)
    atlas[1:6, 1:6], atlas[1:6, 6:9], atlas[6:8, 1:9] = colors
    regions = [(1, 6, 5, 3), (6, 1, 2, 8), (1, 1, 5, 5)]
    layout, textures, addresses, rgb = build_texture_pyramid(atlas, regions)
    assert layout == (((5, 3), (2, 1), (1, 1)), ((2, 8), (1, 4), (1, 2), (1, 1)), ((5, 5), (2, 2), (1, 1)))
    assert addresses == ((0, 15, 17), (18, 34, 38, 40), (41, 66, 70))
    check_colors(rgb, np.repeat(colors[[1, 2, 0]], [18, 23, 30], axis=0), dtype)
    for chain, offsets in zip(textures, addresses, strict=True):
        for level, offset in zip(chain, offsets, strict=True):
            assert level.ctypes.data == rgb[offset].ctypes.data


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_sampler(dtype, nenv):
    atlas = np.zeros((1, 5, 3), dtype)
    atlas[0, 0, 0] = 8
    atlas[0, 4, 2] = 3
    layout, textures, _, _ = build_texture_pyramid(atlas, [(0, 0, 1, 4), (0, 4, 1, 1)])
    texid = np.tile([0, 0, 0, 1], (nenv, 1))
    uv = np.zeros((nenv, 4, 2), dtype)
    lod = np.tile(np.array([0, 1.5, 2, 2], dtype), (nenv, 1))
    valid = np.ones_like(texid, bool)
    rgb, sampled = sample_texture_mip(layout, textures, texid, uv, lod, valid)
    expected = np.array([[8, 0, 0], [3, 0, 0], [2, 0, 0], [0, 0, 3]], dtype)
    np.testing.assert_array_equal(rgb, np.tile(expected, (nenv, 1, 1)), strict=True)
    np.testing.assert_array_equal(sampled, valid, strict=True)


@pytest.mark.parametrize('region', [(-1, 0, 1, 1), (0, -1, 1, 1), (0, 0, 0, 2), (1, 0, 2, 2), (0, 1, 2, 2)])
def test_reference_invalid_region(region):
    with pytest.raises(ValueError, match='region'):
        build_texture_pyramid(np.zeros((2, 2, 3)), [region])
