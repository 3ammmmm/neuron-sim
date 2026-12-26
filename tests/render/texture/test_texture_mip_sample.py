"""Float32 checks shared by the NKI simulator and scheduled trn2 replay, then the reference filter on its own.

The compiled cases compile once and execute fresh batches on the physical-memory BIR simulator.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.texture.texture_mip_sample.reference import sample_texture_mip
from tests.support import compiled
from tests.support.chip_probe import resources

LAYOUT = (((4, 8), (2, 4), (1, 1)), ((3, 2),), ((1, 3), (1, 1)))


def frame(nenv):
    def image(height, width, offset):
        label = np.arange(height * width, dtype=np.float32).reshape(height, width) + offset
        return np.stack((label, label**2, -label), axis=-1)

    textures = [[image(height, width, 1 + 100 * index + 40 * level)
                 for level, (height, width) in enumerate(chain)] for index, chain in enumerate(LAYOUT)]
    textures[2][0] = np.array([[[0, 255, 1], [64, 3, 29], [255, 127, 0]]], np.uint8)
    ids = np.tile(np.array([0, 0, 0, 0, 0, 1, 1, 2, 2, -1, 3, 0, 0, 0, 1, 0], np.int32), (nenv, 1))
    lod = np.tile(np.array([-2, .25, 1, 1.625, 6, .7, 3, 0, .25, 0, 0, 1, 1, np.nan, np.inf, .73],
                           np.float32), (nenv, 1))
    uv = np.random.default_rng(125).random((*ids.shape, 2), dtype=np.float32)
    uv[:, :2] = [(-1, 2), (13/32, 7/16)]
    uv[:, 5:8] = [(1, 0), (.5, .5), (.5, 1)]
    uv[:, 11, 0], uv[:, 12, 1] = np.nan, -np.inf
    valid = np.ones_like(ids, bool)
    valid[:, 15] = False
    return LAYOUT, textures, ids, uv, lod, valid


def check(args, outputs):
    expected, mask = sample_texture_mip(*args)
    colors, sampled = (np.concatenate(parts)[:len(mask)] for parts in zip(*outputs, strict=True))
    assert colors.shape == (len(mask), 1, mask.shape[1], 3) and colors.dtype == np.float32
    assert sampled.shape == (len(mask), 1, mask.shape[1], 1)
    np.testing.assert_array_equal(sampled[:, 0, :, 0], mask.astype(np.int32), strict=True)
    colors = colors[:, 0]
    np.testing.assert_array_equal(colors[~mask], np.zeros_like(expected[~mask]))
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(colors[~finite], expected[~finite])
    assert np.isfinite(colors[finite]).all()
    ratio = np.zeros_like(expected, dtype=np.float64)
    reference = expected[finite].astype(np.float64)
    ratio[finite] = np.abs(colors[finite] - reference) / (np.abs(reference) + 1)
    worst = np.unravel_index(ratio.argmax(), ratio.shape)
    assert ratio[worst] <= 16 * np.finfo(np.float32).eps
    return colors


def runner(spec, kernel, launch):
    from neuron_sim.render.texture.texture_mip_sample import kernel as mip

    def run(args):
        current, data = mip.bind(*args)
        assert current == spec
        outputs = [launch(*batch) for batch in kernel.batches(data)]
        assert len(outputs) == (data.nenv + 127) // 128
        return check(args, outputs)

    return run


@pytest.fixture(scope='module')
def run():
    from neuron_sim.render.texture.texture_mip_sample import kernel as mip

    spec, _ = mip.bind(*frame(7))
    kernel = mip.build(spec)
    return runner(spec, kernel, kernel.simulate_batch)


class SamplingCases:
    @pytest.mark.parametrize('nenv', [1, 7, 129])
    def test_frames(self, run, nenv):
        args = frame(nenv)
        _, textures, _, uv, lod, _ = args
        original = run(args)
        np.testing.assert_array_equal(original[:, 4], np.tile([81, 6561, -81], (nenv, 1)))
        np.testing.assert_array_equal(original[:, 5], np.tile([102, 10404, -102], (nenv, 1)))
        textures[0][1] += 7
        changed = run(args)
        np.testing.assert_array_equal(changed[:, [0, 4]], original[:, [0, 4]])
        assert np.all(changed[:, 1] != original[:, 1])
        lod[:, 1] = 1.75
        moved = run(args)
        assert np.all(moved[:, 1] != changed[:, 1])
        uv[:, 1] = (1, 0)
        assert np.all(run(args)[:, 1] != moved[:, 1])

    def test_tail_identity(self, run):
        args = frame(129)
        before = run(args)
        args[2][128, 1] = 1
        after = run(args)
        np.testing.assert_array_equal(after[:128], before[:128])
        assert np.all(after[128, 1] != before[128, 1])

    def test_nonfinite_channels(self, run):
        args = frame(7)
        args[1][0][1][:] = [np.nan, np.inf, -np.inf]
        args[3][:, 1:4] = (.5, .5)
        colors = run(args)
        np.testing.assert_array_equal(colors[:, 2], np.tile([np.nan, np.inf, -np.inf], (7, 1)))
        assert np.isfinite(colors[:, [0, 4]]).all()

    @pytest.mark.parametrize('level,row,col,numerator', [
        (0, 1, 2, 36), (0, 1, 3, 108), (0, 2, 2, 12), (0, 2, 3, 36),
        (1, 0, 1, 35), (1, 0, 2, 5), (1, 1, 1, 21), (1, 1, 2, 3),
    ])
    def test_footprint(self, run, level, row, col, numerator):
        args = frame(7)
        for image in args[1][0]:
            image.fill(0)
        pulse = np.array([1, -2, 4], np.float32)
        args[1][0][level][row, col] = pulse
        np.testing.assert_array_equal(run(args)[:, 1], np.tile(pulse * (numerator / 256), (7, 1)))


@pytest.mark.simulator
class TestSimulator(SamplingCases):
    pass


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2])
def test_single_level(group):
    from neuron_sim.render.texture.texture_mip_sample import kernel as mip

    image = np.arange(18, dtype=np.float32).reshape(2, 3, 3)
    ids = np.zeros((129, 2, 2), np.uint64)
    ids[0, 0, 0] = 2**32
    uv = np.random.default_rng(7).random((*ids.shape, 2), dtype=np.float32)
    args = (((2, 3),),), ((image,),), ids, uv, np.ones_like(ids, np.float32), np.ones_like(ids, bool)
    spec, data = mip.bind(*args)
    result = mip.build(spec, G=group).simulate(data)
    expected, mask = sample_texture_mip(*args)
    np.testing.assert_array_equal(result.rgb, expected, strict=True)
    np.testing.assert_array_equal(result.sampled, mask, strict=True)


@pytest.mark.simulator
def test_empty_layout():
    from neuron_sim.render.texture.texture_mip_sample import kernel as mip

    args = ((), (), *frame(7)[2:])
    for output, expected in zip(mip.sample_texture_mip(*args), sample_texture_mip(*args), strict=True):
        np.testing.assert_array_equal(output, expected, strict=True)


@pytest.mark.compiled
class TestCompiled(SamplingCases):
    @pytest.fixture(scope='module')
    def run(self, tmp_path_factory):
        from nki import _config

        from neuron_sim.runtime import conv as _conv
        from neuron_sim.render.texture.texture_mip_sample import kernel as mip

        folder = tmp_path_factory.mktemp('mip')
        compiler = compiled.namespace()
        initial = frame(7)
        spec, data = mip.bind(*initial)
        kernel = mip.build(spec)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
            neff, first = compiler['compile_trn2'](kernel.function, *next(kernel.batches(data)),
                                                   artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert compiler['instruction_counts'](folder)['GATHER'] >= 10
        check(initial, [first])
        work = folder / 'sg00'
        program, = work.glob('bir_debug.*after-hbm_usage*.json')
        package = Path(find_spec('neuronxcc').origin).parent
        driver = package / 'starfish/bin/walrus_driver'
        tables = package / 'pwp/pwp_bin_trainium/act_info.json'
        outputs = [work / f'value_output_{index}-birsim.npy' for index in range(2)]

        def replay(*inputs):
            for name, value in zip(kernel.reads, inputs, strict=True):
                np.save(work / f'{name}.npy', value)
            for path in outputs:
                path.unlink()
            subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                            '--enable-check-outputs=false', f'--program-dir={folder}',
                            f'--act-root-json={tables}'], cwd=work, check=True)
            return tuple(np.load(path) for path in outputs)

        return runner(spec, kernel, replay)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_check(result, expected, mask, dtype):
    rgb, sampled = result
    np.testing.assert_array_equal(rgb, np.asarray(expected, dtype), strict=True)
    np.testing.assert_array_equal(sampled, np.asarray(mask, bool), strict=True)


def test_level_colors(dtype):
    sizes = ((3, 7), (1, 3), (1, 1))
    chain = [np.broadcast_to(color, (*size, 3)) for size, color in zip(sizes, np.eye(3, dtype=dtype), strict=True)]
    lod = np.array([[-8, 0, .25, .5, .875, 1, 1.75, 2, np.finfo(dtype).max]], dtype)
    valid = np.ones(lod.shape, bool)
    uv = np.full((*lod.shape, 2), .375, dtype)
    result = sample_texture_mip([sizes], [chain], np.zeros(lod.shape, int), uv, lod, valid)
    reference_check(result, [[[1, 0, 0], [1, 0, 0], [.75, .25, 0], [.5, .5, 0], [.125, .875, 0],
                              [0, 1, 0], [0, .25, .75], [0, 0, 1], [0, 0, 1]]], valid, dtype)


@pytest.mark.parametrize(('level', 'row', 'col', 'weight'), [
    (0, 1, 2, 9), (0, 1, 3, 27), (0, 2, 2, 3), (0, 2, 3, 9),
    (1, 0, 1, 35), (1, 0, 2, 5), (1, 1, 1, 21), (1, 1, 2, 3),
])
def test_eight_texel_weights(dtype, level, row, col, weight):
    """At (13/32,7/16) the two footprints start at (2.75,1.25) and (1.125,.375)."""
    sizes = ((4, 8), (2, 4))
    chain = [np.zeros((*size, 3), dtype) for size in sizes]
    chain[level][row, col] = [1, -2, 4]
    uv = np.array([[13 / 32, 7 / 16]], dtype)
    result = sample_texture_mip([sizes], [chain], np.array([0]), uv, np.array([.25], dtype), np.array([True]))
    factor = weight / (64 if level == 0 else 256)
    reference_check(result, [[factor, -2 * factor, 4 * factor]], [True], dtype)


def labeled(height, width, offset, dtype):
    label = np.arange(height * width, dtype=dtype).reshape(height, width) + offset
    return np.stack((label, label**2, -label), axis=-1)


def test_texel_ids_and_edges(dtype):
    layout = (((2, 4), (1, 2), (1, 1)), ((4, 2), (2, 1)))
    wide, row, end = labeled(2, 4, 1, dtype), labeled(1, 2, 11, dtype), labeled(1, 1, 21, dtype)
    tall, col = labeled(4, 2, 31, dtype), labeled(2, 1, 41, dtype)
    texid = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], np.uint32)
    uv = np.array([[[.625, .75], [.75, .625], [-3, 2], [2, -3]],
                   [[.5, .5], [.5, .5], [.125, .625], [.625, .125]]], dtype)
    lod = np.array([[0, 0, -1, 0], [1.5, 1.5, 1, 1]], dtype)
    valid = np.ones_like(texid, bool)
    result = sample_texture_mip(layout, ((wide, row, end), (tall, col)), texid, uv, lod, valid)
    expected = [[wide[1, 2], tall[2, 1], wide[1, 0], tall[0, 1]],
                [(col[0, 0] + col[1, 0]) / 2, (row[0, 0] + row[0, 1] + 2 * end[0, 0]) / 4,
                 (col[0, 0] + 3 * col[1, 0]) / 4, (row[0, 0] + 3 * row[0, 1]) / 4]]
    reference_check(result, expected, valid, dtype)


def test_single_level_odd_width(dtype):
    image = labeled(2, 3, 1, dtype)
    uv = np.array([[.25, .375], [.5, .5], [.875, .875], [.125, .125]], dtype)
    valid = np.ones(4, bool)
    result = sample_texture_mip([[(2, 3)]], [[image]], np.zeros(4, int), uv, np.array([9, .5, 0, -1], dtype), valid)
    mixed = (9 * image[0, 0] + 3 * image[0, 1] + 3 * image[1, 0] + image[1, 1]) / 16
    reference_check(result, [mixed, (image[0, 1] + image[1, 1]) / 2, image[1, 2], image[0, 0]], valid, dtype)


def test_bytes_and_shading(dtype):
    image = np.array([[[0, 0, 0], [255, 64, 3]]], np.uint8)
    last = np.array([[[2, 0, -1]]], np.float64)
    texid = np.array([[0, -1, 0, 0]])
    uv = np.array([[[0, 0], [0, 0], [1, 1], [.5, .5]]], dtype)
    lod = np.array([[0, 0, 0, .5]], dtype)
    valid = np.ones_like(texid, bool)
    result = sample_texture_mip([[(1, 2), (1, 1)]], [[image, last]], texid, uv, lod, valid)
    right = np.array([1, 64 / 255, 3 / 255], dtype)
    mixed = right / 4 + np.array([1, 0, -.5], dtype)
    reference_check(result, [[[0, 0, 0], [0, 0, 0], right, mixed]], [[True, False, True, True]], dtype)


@pytest.mark.parametrize('empty', [False, True])
def test_invalid_queries(dtype, empty):
    layout, textures = ((), ()) if empty else ([[(1, 1)]], [[np.ones((1, 1, 3), dtype)]])
    texid = np.array([-1, 1, 0, 0, 0, 0, 0, 0, 0])
    valid = np.ones(9, bool)
    valid[2] = False
    uv = np.zeros((9, 2), dtype)
    uv[3, 0], uv[4, 1] = np.nan, np.inf
    lod = np.array([0, 0, 0, 0, 0, np.nan, np.inf, -np.inf, 0], dtype)
    with np.errstate(all='raise'):
        result = sample_texture_mip(layout, textures, texid, uv, lod, valid)
    mask = np.zeros(9, bool)
    mask[-1] = not empty
    reference_check(result, np.repeat(mask[:, None], 3, axis=1), mask, dtype)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reused_frame_buffers(dtype, nenv):
    layout = (((1, 2), (1, 1)), ((1, 1),))
    first, last, other = labeled(1, 2, 1, dtype), labeled(1, 1, 8, dtype), labeled(1, 1, 12, dtype)
    texid = np.zeros((nenv, 1, 4), int)
    uv = np.zeros((*texid.shape, 2), dtype)
    lod = np.zeros(texid.shape, dtype)
    valid = np.ones(texid.shape, bool)
    args = layout, ((first, last), (other,)), texid, uv, lod, valid
    before = sample_texture_mip(*args)
    original = np.broadcast_to(first[0, 0], (*texid.shape, 3)).copy()
    first[0, 0] = [7, 2, 1]
    last[0, 0] = [0, 0, 4]
    uv[-1, 0, 0, 0] = 1
    lod[-1, 0, 1] = .75
    texid[-1, 0, 2] = 1
    valid[-1, 0, 3] = False
    expected = np.broadcast_to(first[0, 0], original.shape).copy()
    expected[-1, 0] = [first[0, 1], [1.75, .5, 3.25], other[0, 0], [0, 0, 0]]
    reference_check(sample_texture_mip(*args), expected, valid, dtype)
    reference_check(before, original, np.ones_like(valid), dtype)


@pytest.mark.parametrize('layout', [(), ((),), (((2, 1),),), (((1, 2), (1, 1)),)])
def test_layout_mismatch(dtype, layout):
    with pytest.raises(ValueError):
        sample_texture_mip(layout, [[np.zeros((1, 2, 3), dtype)]], np.array([0]), np.zeros((1, 2), dtype),
                           np.zeros(1, dtype), np.array([False]))
