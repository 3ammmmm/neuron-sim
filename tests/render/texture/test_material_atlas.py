"""Compare both NKI execution paths with the float32 material atlas sampler."""

import math
import subprocess
from importlib.util import find_spec
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.texture.material_atlas.reference import sample_material_atlas
from tests.support import compiled

MODES = ('repeat', 'mirror', 'clamp')


def frame(nenv, modes=('repeat', 'mirror')):
    shape = (nenv, 2, 4)
    matid = np.arange(nenv * 8).reshape(shape) % 4
    matid[:] = (matid + np.arange(nenv)[:, None, None] // 5) % 4
    rng = np.random.default_rng(135 + nenv)
    uv = rng.uniform(-4, 4, (*shape, 2)).astype(np.float32)
    lod = rng.uniform(-1, 3, shape).astype(np.float32)
    return *scene(np.float32, modes), matid, uv, lod, np.ones(shape, bool)


def compare(args, outputs):
    expected, ids, mask = sample_material_atlas(*args)
    nenv = len(mask)
    assert len(outputs) == (nenv + 127) // 128
    for values, texid, sampled in outputs:
        assert values.dtype == np.float32 and values.shape == (128, 1, 8, 9)
        assert texid.dtype == sampled.dtype == np.int32 and texid.shape == sampled.shape == (128, 1, 8, 3)
    values, texid, sampled = (np.concatenate(parts)[:nenv] for parts in zip(*outputs, strict=True))
    np.testing.assert_array_equal(texid.reshape(ids.shape), ids.astype(np.int32), strict=True)
    np.testing.assert_array_equal(sampled.reshape(mask.shape), mask.astype(np.int32), strict=True)
    values = values.reshape(expected.shape)
    np.testing.assert_array_equal(values[~mask], expected[~mask], strict=True)
    for classify in (np.isnan, np.isposinf, np.isneginf):
        np.testing.assert_array_equal(classify(values), classify(expected))
    finite = np.isfinite(expected)
    ratio = np.zeros(expected.shape, np.float64)
    reference = expected[finite].astype(np.float64)
    ratio[finite] = abs(values[finite] - reference) / (1 + abs(reference))
    worst = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
    assert ratio[worst] <= 16 * np.finfo(np.float32).eps, (worst, values[worst], expected[worst])
    return values


@pytest.fixture(scope='module', params=[pytest.param('level1', marks=pytest.mark.simulator),
                                        pytest.param('level2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.render.texture.material_atlas import kernel as material_atlas

    initial = frame(7)
    spec, data = material_atlas.bind(*initial)
    kernel = material_atlas.build(spec)
    if request.param == 'level1':
        launch = kernel.simulate_batch
    else:
        folder = tmp_path_factory.mktemp('atlas')
        compiler = compiled.namespace()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
            neff, first = compiler['compile_trn2'](kernel.function, *next(kernel.batches(data)),
                                                   artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        assert compiler['instruction_counts'](folder)['GATHER'] > 0
        compare(initial, [first])
        work = folder / 'sg00'
        program, = work.glob('bir_debug.*after-hbm_usage*.json')
        driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
        outputs = [work / f'value_output_{index}-birsim.npy' for index in range(3)]

        def launch(*inputs):
            for name, value in zip(kernel.reads, inputs, strict=True):
                np.save(work / f'{name}.npy', value)
            for path in outputs:
                path.unlink()
            subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                            '--enable-check-outputs=false', f'--program-dir={folder}',
                            f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True, timeout=60)
            return tuple(np.load(path) for path in outputs)

    def execute(args):
        model, bound = material_atlas.bind(*args)
        assert model == spec
        return compare(args, [launch(*inputs) for inputs in kernel.batches(bound)])

    return execute


@pytest.mark.parametrize('modes', list(product(MODES, repeat=2)))
def test_adjacent_rectangles(run, modes):
    args = frame(7, modes)
    matid, uv, lod, _ = args[4:]
    matid.fill(0)
    uv.reshape(7, 8, 2)[:] = [(0, 0), (1, 1), (-.0625, .9375), (.875, -.125), (-2.75, 3.25),
                             (1.25, -1.75), (.5, .5), (.99999, -.00001)]
    lod[:] = np.array([-2, 0, .375, 1, 1.75, 2, 99])[:, None, None]
    result = run(args)
    np.testing.assert_array_equal(result[-1, :, :, 0], np.broadcast_to([64, -64, 1], (2, 4, 3)))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_switch_frame(run, nenv):
    args = frame(nenv)
    atlas, _, bindings, constants, matid, _, _, valid = args
    before = run(args)
    matid[:] = (matid + 1) % 4
    after = run(args)
    assert np.any(before != after)
    bindings[0], bindings[2] = bindings[2], bindings[0]
    constants[:] *= -1
    atlas[0][:] *= -1
    valid[-1, 0, 0] = False
    current = run(args)
    assert np.any(current != after)
    if nenv > 128:
        matid[-1] = 2
        tail = run(args)
        np.testing.assert_array_equal(current[:-1], tail[:-1])
        assert np.any(current[-1] != tail[-1])


def test_invalid_queries(run):
    args = frame(7)
    matid, uv, lod, valid = args[4:]
    matid[:, 0] = [-1, 4, 2**32, -(2**32)]
    uv[:, 1, 0, 0] = np.nan
    uv[:, 1, 1, 1] = -np.inf
    lod[:, 1, 2] = np.inf
    valid[:, 1, 3] = False
    valid[-1, 1, 3] = True
    run(args)


def test_mixed_bytes_and_black(run):
    args = frame(129)
    atlas, _, _, _, matid, uv, lod, _ = args
    atlas[0] = np.random.default_rng(35).integers(0, 256, atlas[0].shape, dtype=np.uint8)
    atlas[0][1, 1] = 0
    matid[0, 0, 0] = 0
    uv[0, 0, 0] = .1, 1 / 6
    lod[0, 0, 0] = 0
    np.testing.assert_array_equal(run(args)[0, 0, 0, 0], np.zeros(3, np.float32))


def test_inactive_nan_level(run):
    args = frame(7)
    args[0][1][2, 4] = np.nan
    args[4].fill(0)
    args[6][:, 0] = 0
    args[6][:, 1] = 1
    result = run(args)
    assert np.isfinite(result[:, 0]).all() and np.isnan(result[:, 1]).any()


def test_repacked_chains(run):
    args = frame(129)
    atlas, layout, bindings, constants, *queries = args
    previous = run(args)
    moved = (layout[1], layout[2], layout[0])
    current = run((atlas, moved, bindings, constants, *queries))
    assert np.any(previous != current)


def test_fractional_transform(run):
    args = frame(129)
    args[2][0] = ((1, (-1.24, .371), (.3, -.63), ('mirror', 'repeat')), None, args[2][0][0])
    args[4].fill(0)
    args[5][0, 0] = [(1e10, -1e11), (-1e9, 1e8), (-.001, .999), (1, 0)]
    run(args)


@pytest.mark.simulator
def test_level1_no_textures():
    from neuron_sim.render.texture.material_atlas import kernel as material_atlas

    args = frame(7)
    query = ([], [], [(None,) * 3] * 4, *args[3:])
    actual = material_atlas.sample_material_atlas(*query)
    for result, expected in zip(actual, sample_material_atlas(*query), strict=True):
        np.testing.assert_array_equal(result, expected, strict=True)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def scene(dtype, modes=('repeat', 'mirror')):
    atlas = [np.full((*size, 3), -8192, dtype) for size in [(8, 11), (5, 7), (3, 4)]]
    layout = (
        ((1, 1, 3, 5), (2, 4, 1, 2), (1, 2, 1, 1)),
        ((1, 6, 5, 2), (1, 3, 3, 1)),
        ((4, 1, 2, 4),),
    )
    for index, chain in enumerate(layout):
        for level, (top, left, height, width) in enumerate(chain):
            labels = np.arange(height * width).reshape(height, width) + 32 * level + 96 * index
            atlas[level][top:top + height, left:left + width] = np.stack((labels, -labels, labels % 7), axis=-1)
    first = (0, (1, 1), (0, 0), modes)
    second = (1, (-2, .5), (.25, -.5), ('mirror', 'repeat'))
    third = (2, (.5, -1), (-.25, .125), ('clamp', 'mirror'))
    shared = (0, (-1, 2), (.125, .25), ('repeat', 'clamp'))
    bindings = [(first, second, third), (second, None, first), (None, None, None), (first, shared, None)]
    constants = np.arange(36, dtype=dtype).reshape(4, 3, 3) + 300
    return atlas, layout, bindings, constants


def address(tap, size, mode):
    block, local = divmod(tap, size)
    if mode == 'clamp':
        return min(max(tap, 0), size - 1)
    if mode == 'mirror' and block % 2:
        return size - 1 - local
    return local


def reference(atlas, layout, bindings, constants, matid, uv, lod, valid):
    textures = [[atlas[level][top:top + height, left:left + width].copy()
                 for level, (top, left, height, width) in enumerate(chain)] for chain in layout]
    expected = np.zeros((*matid.shape, 3, 3), uv.dtype)
    identities = np.full((*matid.shape, 3), -1, np.intp)
    sampled = np.zeros(identities.shape, bool)
    for pixel in np.ndindex(matid.shape):
        material = int(matid[pixel])
        if not valid[pixel] or not 0 <= material < len(bindings) or not np.isfinite([*uv[pixel], lod[pixel]]).all():
            continue
        for channel, binding in enumerate(bindings[material]):
            slot = (*pixel, channel)
            if binding is None:
                expected[slot] = constants[material, channel]
                continue
            index, scale, offset, modes = binding
            identities[slot], sampled[slot] = index, True
            chain = textures[index]
            depth = min(max(float(lod[pixel]), 0), len(chain) - 1)
            total = np.zeros(3)
            for level in {math.floor(depth), math.ceil(depth)}:
                image = chain[level]
                height, width = image.shape[:2]
                horizontal = (float(uv[pixel][0]) * scale[0] + offset[0]) * width - .5
                vertical = (float(uv[pixel][1]) * scale[1] + offset[1]) * height - .5
                for delta_col, delta_row in product(range(2), repeat=2):
                    col = math.floor(horizontal) + delta_col
                    row = math.floor(vertical) + delta_row
                    weight = (1 - abs(horizontal - col)) * (1 - abs(vertical - row)) * (1 - abs(depth - level))
                    texel = image[address(row, height, modes[1]), address(col, width, modes[0])]
                    total += texel.astype(float) * weight / (255 if image.dtype == np.uint8 else 1)
            expected[slot] = total
    return expected, identities, sampled


def check(*args):
    result = sample_material_atlas(*args)
    for actual, expected in zip(result, reference(*args), strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
    return result


@pytest.mark.parametrize('modes', list(product(('repeat', 'mirror', 'clamp'), repeat=2)))
def test_local_edges(dtype, modes):
    coords = [(0, 0), (1, 1), (-.0625, .9375), (.875, -.125), (-2.75, 3.25), (1.25, -1.75), (.5, .5)]
    levels = [-2, 0, .375, 1, 1.75, 2, 99]
    shape = (len(levels), len(coords))
    uv = np.broadcast_to(np.array(coords, dtype), (*shape, 2))
    lod = np.broadcast_to(np.array(levels, dtype)[:, None], shape)
    check(*scene(dtype, modes), np.zeros(shape, int), uv, lod, np.ones(shape, bool))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reference_switch_frame(dtype, nenv):
    model = scene(dtype)
    matid = np.arange(nenv * 4).reshape(nenv, 1, 4) % 4
    uv = np.arange(matid.size * 2, dtype=dtype).reshape(*matid.shape, 2) / 8 - 2
    lod = np.array([0, .25, 1, 1.5], dtype)[matid]
    valid = np.ones(matid.shape, bool)
    args = (*model, matid, uv, lod, valid)
    before = check(*args)
    snapshot = [array.copy() for array in before]
    matid[:] = (matid + 2) % 4
    valid[-1, 0, 3] = False
    model[0][0][:] *= -1
    check(*args)
    for previous, original in zip(before, snapshot, strict=True):
        np.testing.assert_array_equal(previous, original, strict=True)


def test_reference_invalid_queries(dtype):
    matid = np.array([-1, 4, 0, 1, 2, 3, 0])
    uv = np.zeros((7, 2), dtype)
    uv[2, 0], uv[3, 1] = np.nan, -np.inf
    lod = np.array([0, 1, 2, 0, np.inf, np.nan, 0], dtype)
    with np.errstate(all='raise'):
        check(*scene(dtype), matid, uv, lod, np.arange(7) < 6)


def test_no_textures(dtype):
    constants = np.arange(18, dtype=dtype).reshape(2, 3, 3)
    check([], [], [(None,) * 3] * 2, constants, np.array([1, 0]), np.ones((2, 2), dtype),
          np.zeros(2, dtype), np.ones(2, bool))


def test_black_and_bytes(dtype):
    image = np.array([[[255, 255, 255], [0, 0, 0], [64, 255, 3]]], np.uint8)
    binding = (0, (1, 1), (0, 0), ('repeat', 'repeat'))
    values, identities, sampled = check([image], [[(0, 1, 1, 2)]], [(None, binding, None)],
                                        np.zeros((1, 3, 3), dtype), np.zeros(2, int),
                                        np.array([[.25, .5], [.75, .5]], dtype), np.zeros(2, dtype), np.ones(2, bool))
    np.testing.assert_array_equal(values[0], np.zeros((3, 3), dtype))
    np.testing.assert_array_equal(identities[0], [-1, 0, -1])
    np.testing.assert_array_equal(sampled[0], [False, True, False])


@pytest.mark.parametrize('rect', [(-1, 0, 1, 1), (0, 0, 0, 1), (1, 3, 1, 2)])
def test_bad_last_level(dtype, rect):
    atlas, layout, bindings, constants = scene(dtype)
    layout = (layout[0][:2] + (rect,), *layout[1:])
    with pytest.raises(ValueError, match='rectangle'):
        sample_material_atlas(atlas, layout, bindings, constants, np.array([0]), np.zeros((1, 2), dtype),
                              np.array([2], dtype), np.array([True]))
