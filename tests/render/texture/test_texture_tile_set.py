"""Compare one runtime binding on NKI and replayed post-allocation trn2 BIR."""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.texture.texture_tile_set.reference import sample_texture_tile_set
from tests.support import compiled
from tests.support.chip_probe import resources

LAYOUT = (((4, 4), (2, 2), (1, 1)), ((4, 4), (2, 2)), ((3, 5),), ((5, 3), (1, 2)))
TILES = {(-1, -1): 2, (0, -1): 0, (-1, 0): 3, (0, 0): 1}


def frame(nenv):
    rng = np.random.default_rng(176)
    textures = [[rng.random((*size, 3), dtype=np.float32) for size in chain] for chain in LAYOUT]
    textures[2][0] = rng.integers(256, size=(3, 5, 3), dtype=np.uint8)
    shape = (nenv, 6)
    uv = rng.uniform(-.8, .8, (*shape, 2)).astype(np.float32)
    uv[:, :4] = [(0, 0), (-.03125, .0625), (.125, .125), (1.25, -.5)]
    offsets = rng.uniform(-.2, .2, (*shape, 3, 2)).astype(np.float32)
    offsets[:, :4] = 0
    weights = rng.uniform(.01, 2, (*shape, 3)).astype(np.float32)
    weights[:, :4] = (1, 0, 0)
    lod = np.broadcast_to(np.array([.25, 1.625, -1, .75, 9, .37], np.float32), shape).copy()
    return LAYOUT, textures, TILES.copy(), uv, offsets, weights, lod, np.ones(shape, bool), (.25, .5, .75)


def check(args, outputs):
    from neuron_sim.render.texture.texture_tile_set import kernel as texture_tile_set

    expected = sample_texture_tile_set(*args)
    result = []
    for name, reference, batches in zip(texture_tile_set.BINDING.writes, expected, zip(*outputs, strict=True),
                                        strict=True):
        values = np.concatenate(batches)[:len(reference)].reshape(reference.shape)
        result.append(values)
        if name in ('ids', 'fallback'):
            np.testing.assert_array_equal(values, reference.astype(np.int32), strict=True)
        else:
            assert values.dtype == reference.dtype == np.float32
            finite = np.isfinite(reference)
            np.testing.assert_array_equal(values[~finite], reference[~finite])
            wanted = reference[finite].astype(np.float64)
            ratio = np.abs(values[finite] - wanted) / (1 + np.abs(wanted)) / (16 * np.finfo(np.float32).eps)
            assert ratio.max(initial=0) <= 1
            np.testing.assert_array_equal(values[reference == 0], 0)
    return result


def compile_replay(kernel, data, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *next(kernel.batches(data)),
                                               artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    check(frame(1), [first])
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert compiler['instruction_counts'](folder)['GATHER'] > 0
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(4)]

    def launch(*inputs):
        for name, value in zip(kernel.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    return launch


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.render.texture.texture_tile_set import kernel as texture_tile_set

    spec, data = texture_tile_set.bind(*frame(1))
    kernel = texture_tile_set.build(spec)
    launch = (kernel.simulate_batch if request.param == 'nki' else
              compile_replay(kernel, data, tmp_path_factory.mktemp('tiles')))

    def sample(args, *, poison_padding=False):
        current, data = texture_tile_set.bind(*args)
        assert current == spec
        batches = []
        for batch in kernel.batches(data):
            if poison_padding:
                table = batch[kernel.reads.index('tiles')]
                table[:, :, -1, 2] = np.arange(128)[:, None] % 2 * 2000 - 1000
            batches.append(launch(*batch))
        assert len(batches) == (data.nenv + 127) // 128
        return check(args, batches)

    return sample


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_four_way(run, nenv):
    rgb, ids, trace, fallback = run(frame(nenv))
    np.testing.assert_array_equal(ids[:, 0, 0], np.tile([2, 0, 3, 1], (nenv, 2, 1)))
    np.testing.assert_array_equal(trace[:, 0, 0, 0], .1875)
    np.testing.assert_array_equal(trace[:, 0, 0, 1], .0625)
    assert not fallback[:, 0].any()
    np.testing.assert_array_equal(rgb[:, 3], np.tile([.25, .5, .75], (nenv, 1)))


def test_sparse_rebind(run):
    args = frame(7)
    before = run(args)[0]
    del args[2][-1, 0]
    after, ids, trace, fallback = run(args)
    assert (before[:, 0] != after[:, 0]).any()
    np.testing.assert_array_equal(fallback[:, 0, 0, :, 2], 1)
    np.testing.assert_array_equal(ids[:, 1], -1)
    np.testing.assert_array_equal(trace[:, 1, 0, 0, 0], 1.)
    args[2][-1, 0] = 0
    args[3][:, 1] = (-.5, .5)
    assert (run(args)[1][:, 1] == 0).any()


def test_tail(run):
    args = frame(129)
    before = run(args)[0]
    args[3][128, 0] = (3, 4)
    after = run(args)[0]
    np.testing.assert_array_equal(before[:128], after[:128])
    assert np.any(before[128, 0] != after[128, 0])


def test_distant_taps(run):
    args = frame(7)
    args[2].clear()
    args[2].update({(-3, 2): 0, (4, 2): 2})
    args[3][:, 2] = (-2.0625, 2.125)
    args[4][:, 2] = [(0, 0), (6.375, 0), (1, 0)]
    args[5][:, 2] = (2, 1, 1)
    _, ids, trace, fallback = run(args)
    np.testing.assert_array_equal(ids[:, 2, 0, 0, 0], 0)
    np.testing.assert_array_equal(ids[:, 2, 1, 0], np.tile([-1, -1, 2, 2], (7, 1)))
    np.testing.assert_array_equal(ids[:, 2, 2], -1)
    np.testing.assert_array_equal(trace[:, 2, 0, 0, 1], .125)
    np.testing.assert_array_equal(fallback[:, 2, 0, 0, 1], 1)


def test_invalid(run):
    args = frame(7)
    args[4][:, 0, 2] = (np.nan, np.inf)
    args[3][:, 1, 0] = np.inf
    args[5][:, 2] = (2, -1, 4)
    args[5][:, 3] = 0
    args[6][:, 4] = np.nan
    args[7][:, 5] = False
    rgb, ids, trace, fallback = run(args)
    np.testing.assert_array_equal(rgb[:, 1:], 0)
    np.testing.assert_array_equal(ids[:, 1:], -1)
    assert not fallback[:, 1:].any() and not trace[:, 1:].any()
    assert np.all(rgb[:, 0] > 0)


def test_weight_scale(run):
    args = frame(7)
    args[5][:, 0] = (2, 3, 6)
    args[5][:, 3] = (0, 0, 41)
    before = run(args)
    np.testing.assert_array_equal(before[2][:, 3, 2, 0, 0], 1.)
    np.testing.assert_array_equal(before[3][:, 3].sum(axis=(1, 2, 3)), 1)
    args[5][:, [0, 3]] *= 8
    for original, scaled in zip(before, run(args), strict=True):
        np.testing.assert_array_equal(original, scaled)


def test_invalid_addresses(run):
    args = frame(7)
    args[1][0][2].fill(np.nan)
    args[3][:, 4] = (1e30, -1e30)
    args[5][:, 5, 0] = np.inf
    rgb = run(args)[0]
    assert np.isnan(rgb[:, 1]).all()
    assert np.isfinite(rgb[:, [0, 2, 3, 4, 5]]).all()


def test_bad_table_slot(run):
    args = frame(7)
    del args[2][0, 0]
    rgb, ids, _, fallback = run(args, poison_padding=True)
    assert np.isfinite(rgb).all()
    np.testing.assert_array_equal(ids[:, 0], -1)
    np.testing.assert_array_equal(fallback[:, 0, 0, 0, 0], 1)
    np.testing.assert_array_equal(fallback[:, 0].sum(axis=(1, 2, 3)), 1)
    np.testing.assert_array_equal(fallback[:, 1, 0, :, 3], 1)
    args[2][0, 0] = 1
    del args[2][-1, -1]
    np.testing.assert_array_equal(run(args, poison_padding=True)[1][:, 0, 0, :, 3], 1)


def test_empty_table(run):
    args = frame(1)
    args[2].clear()
    rgb, ids, trace, fallback = run((*args[:-1], (1., 0., .5)))
    np.testing.assert_array_equal(rgb[0, 0], [1., 0., .5])
    np.testing.assert_array_equal(ids, -1)
    np.testing.assert_array_equal(fallback, trace > 0)
    assert not trace[..., 1, :].any()


def test_edge_impulse(run):
    args = frame(1)
    for chain in args[1]:
        for image in chain:
            image.fill(0)
    args[1][3][0][1, -1] = (1, 2, 4)
    args[3][0, 2] = (0, .375)
    rgb = run(args)[0]
    np.testing.assert_array_equal(rgb[0, 2], [.3125, .625, 1.25])


def test_level_rebind(run):
    args = frame(7)
    args[3][:, 1] = (.5, -.5)
    args[1][0][1].fill(1)
    args[1][0][2].fill(3)
    np.testing.assert_array_equal(run(args)[0][:, 1], 2.25)
    args[6][:, 1] = 2
    args[1][0][2].fill(5)
    np.testing.assert_array_equal(run(args)[0][:, 1], 5)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


DEFAULT = (1., .25, .75)


def sample(chains, tiles, uv, lod=0, offsets=((0, 0),), weights=(1,), valid=True):
    layout = [[image.shape[:2] for image in chain] for chain in chains]
    shape = uv.shape[:-1]
    taps = np.shape(weights)[-1]
    return sample_texture_tile_set(
        layout, chains, tiles, uv, np.broadcast_to(np.asarray(offsets, uv.dtype), (*shape, taps, 2)),
        np.broadcast_to(np.asarray(weights, uv.dtype), (*shape, taps)),
        np.broadcast_to(np.asarray(lod, uv.dtype), shape), np.broadcast_to(valid, shape), DEFAULT,
    )


def compare(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    ratio = np.abs(actual.astype(float) - expected) / (1 + np.abs(expected)) / (16 * np.finfo(dtype).eps)
    assert ratio.max() <= 1


def dense_reference(chains, uv, lod, offsets):
    images = [np.vstack((np.hstack((level[2], level[0])), np.hstack((level[3], level[1]))))
              for level in zip(*chains, strict=True)]
    expected = np.zeros((*lod.shape, 3))
    for pixel in np.ndindex(lod.shape):
        depth = min(len(images) - 1, max(0., float(lod[pixel])))
        for offset, mass in zip(offsets, (.25, .5, .25), strict=True):
            point = (uv[pixel].astype(float) + offset + 1) / 2
            for level, image in enumerate(images):
                horizontal, vertical = point * image.shape[1::-1] - .5
                for row in range(image.shape[0]):
                    for col in range(image.shape[1]):
                        area = max(0, 1 - abs(horizontal - col)) * max(0, 1 - abs(vertical - row))
                        expected[pixel] += mass * max(0, 1 - abs(depth - level)) * area * image[row, col]
    return expected


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dense_seams(dtype, nenv):
    rng = np.random.default_rng(76)
    chains = [[rng.random((height, width, 3)).astype(dtype) for height, width in [(5, 7), (2, 3), (1, 1)]]
              for _ in range(4)]
    uv = rng.integers(-16, 17, (nenv, 5, 2)).astype(dtype) / 64
    uv[:, :3] = [[0, 0], [-1 / 64, 0], [0, 1 / 64]]
    lod = rng.choice([-.5, 0., .375, 1., 1.75, 9.], uv.shape[:-1]).astype(dtype)
    offsets = np.array([[-.25, .125], [0, 0], [.25, -.125]], dtype)
    rgb, ids, trace, fallback = sample(chains, TILES, uv, lod, offsets, (1, 2, 1))
    compare(rgb, dense_reference(chains, uv, lod, offsets), dtype)
    np.testing.assert_array_equal(trace.sum(axis=(-2, -1)), np.tile([.25, .5, .25], (nenv, 5, 1)))
    np.testing.assert_array_equal(ids >= 0, trace > 0)
    assert not fallback.any()


def test_four_way_identity(dtype):
    chains = [[np.zeros((4, 4, 3), dtype), np.zeros((2, 2, 3), dtype)] for _ in range(4)]
    uv = np.array([[0, 0], [-1 / 16, 1 / 16]], dtype)
    rgb, ids, trace, fallback = sample(chains, TILES, uv, .25)
    np.testing.assert_array_equal(ids, np.tile([2, 0, 3, 1], (2, 1, 2, 1)), strict=True)
    expected = np.array([[[48, 48, 48, 48], [16, 16, 16, 16]],
                         [[36, 12, 108, 36], [15, 9, 25, 15]]], dtype) / 256
    np.testing.assert_array_equal(trace[:, 0], expected, strict=True)
    np.testing.assert_array_equal(rgb, 0)
    assert not fallback.any()


def edge_color(image, horizontal, vertical):
    rows, cols = image.shape[:2]
    result = np.zeros(3)
    for row in range(rows):
        for col in range(cols):
            dx = abs(col - min(cols - 1, max(0, horizontal * cols - .5)))
            dy = abs(row - min(rows - 1, max(0, vertical * rows - .5)))
            result += max(0, 1 - dx) * max(0, 1 - dy) * image[row, col].astype(float)
    return result / (255 if image.dtype == np.uint8 else 1)


def point_reference(chains, point, depth):
    origin = tuple(map(math.floor, point))
    owner = chains[TILES[origin]]
    result = np.zeros(3)
    for level in range(math.floor(depth), math.ceil(depth) + 1):
        height, width = owner[min(level, len(owner) - 1)].shape[:2]
        horizontal, vertical = (point - origin) * [width, height] - .5
        for row in (math.floor(vertical), math.floor(vertical) + 1):
            for col in (math.floor(horizontal), math.floor(horizontal) + 1):
                weight = (1 - abs(row - vertical)) * (1 - abs(col - horizontal)) * (1 - abs(depth - level))
                if weight == 0:
                    continue
                target = (origin[0] + col // width, origin[1] + row // height)
                chain = chains[TILES[target]]
                local_u = 1 if col < 0 else 0 if col >= width else (col + .5) / width
                local_v = 1 if row < 0 else 0 if row >= height else (row + .5) / height
                result += weight * edge_color(chain[min(level, len(chain) - 1)], local_u, local_v)
    return result


@pytest.mark.parametrize('depth', [0., .625, 1.25, 2.])
def test_independent_chains(dtype, depth):
    rng = np.random.default_rng(176)
    sizes = [[(5, 2)], [(3, 7), (1, 3), (1, 1)], [(2, 4), (1, 2)], [(6, 3), (3, 1)]]
    chains = [[rng.integers(256, size=(*size, 3), dtype=np.uint8) for size in chain] for chain in sizes]
    uv = np.array([[0, 0], [.0625, -.125], [-.125, .0625], [-.03125, -.0625]], dtype)
    offsets = np.array([[-.125, .125], [.125, -.125]], dtype)
    rgb, _, trace, fallback = sample(chains, TILES, uv, depth, offsets, (2, 3))
    expected = np.array([sum(mass * point_reference(chains, point + offset, depth)
                             for offset, mass in zip(offsets, (.4, .6), strict=True)) for point in uv.astype(float)])
    compare(rgb, expected, dtype)
    compare(trace.sum(axis=(-2, -1)), np.tile([.4, .6], (4, 1)), dtype)
    assert not fallback.any()


def test_missing_and_distant_taps(dtype):
    chains = [[np.full((2, 2, 3), value, dtype)] for value in (0, 999, 2)]
    tiles = {(-3, 2): 0, (4, 2): 2}
    uv = np.array([[-2.125, 2.25]], dtype)
    rgb, ids, trace, fallback = sample(chains, tiles, uv, 0, [(0, 0), (6.375, 0), (1, 0)], [2, 1, 1])
    expected = np.zeros((1, 3, 2, 4), dtype)
    expected[0, :, 0, :2] = [[.375, .125], [.25, 0], [.25, 0]]
    np.testing.assert_array_equal(trace, expected, strict=True)
    wanted = np.full(expected.shape, -1, np.intp)
    wanted[0, :2, 0, 0] = [0, 2]
    np.testing.assert_array_equal(ids, wanted, strict=True)
    np.testing.assert_array_equal(fallback, (expected > 0) & (wanted < 0), strict=True)
    np.testing.assert_array_equal(rgb, np.array([DEFAULT], dtype) * .375 + .5, strict=True)


def test_invalid_and_empty(dtype):
    uv = np.array([[0, 0], [np.inf, 0], [0, 0], [0, 0], [0, 0], [0, 0]], dtype)
    rgb, ids, trace, fallback = sample([], {}, uv, [0, 0, np.nan, 1, 1, 0],
                                       weights=[[1], [1], [1], [0], [-1], [1]], valid=[True] * 5 + [False])
    np.testing.assert_array_equal(rgb[0], np.array(DEFAULT, dtype), strict=True)
    np.testing.assert_array_equal(rgb[1:], 0)
    np.testing.assert_array_equal(ids, -1)
    assert fallback.sum() == trace.sum() == 1 and fallback[0, 0, 0, 0]


def test_edge_and_rebind(dtype):
    chains = [[np.full((1, 1, 3), value, dtype)] for value in (0, 1, 3)]
    tiles = {(-1, 0): 2, (0, 0): 0}
    uv = np.array([[0, .5]], dtype)
    for left in (2, 1):
        tiles[-1, 0] = left
        rgb, ids, trace, fallback = sample(chains, tiles, uv, offsets=[[0, 0], [np.nan, 0]], weights=[1, 0])
        np.testing.assert_array_equal(rgb, chains[left][0][0] / 2, strict=True)
        np.testing.assert_array_equal(ids[0, 0, 0], [left, 0, -1, -1])
        np.testing.assert_array_equal(trace[0, 0, 0], [.5, .5, 0, 0])
        assert not fallback.any() and not trace[0, 1].any()


@pytest.mark.parametrize('bad', [-1, 1])
def test_bad_tile_index(dtype, bad):
    with pytest.raises(ValueError, match='tile index'):
        sample([[np.ones((1, 1, 3), dtype)]], {(0, 0): bad}, np.array([[.5, .5]], dtype))
