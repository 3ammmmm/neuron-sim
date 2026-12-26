"""Compare runtime triplanar inputs on NKI and a single compiled trn2 program."""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.texture.texture_triplanar.reference import sample_texture_triplanar
from tests.support import compiled
from tests.support.chip_probe import resources


def frame(nenv):
    rng = np.random.default_rng(164)
    layout = (((4, 7), (2, 3), (1, 1)), ((5, 3), (2, 1)), ((2, 4),))
    textures = [[rng.random((height, width, 3), dtype=np.float32) for height, width in chain] for chain in layout]
    for image in textures[1]:
        image[..., 2] = .875
    textures[2][0] = rng.integers(0, 256, (2, 4, 3), np.uint8)
    shape = (nenv, 12)
    return dict(layout=layout, textures=textures, texid=np.zeros(shape, np.int32),
                normal_texid=np.ones(shape, np.int32), position=rng.uniform(-3, 3, (*shape, 3)).astype('f'),
                normal=rng.standard_normal((*shape, 3), dtype=np.float32), scale=rng.uniform(-2, 2, shape).astype('f'),
                sharpness=rng.choice([.5, 1, 1.5, 2, 4], shape).astype('f'),
                lod=rng.uniform(-.5, 2.5, shape).astype('f'), valid=np.ones(shape, bool))


def check(args, outputs):
    from neuron_sim.render.texture.texture_triplanar import kernel as tri

    reference = sample_texture_triplanar(**args)
    results = []
    for name, expected, chunks in zip(tri.BINDING.writes, reference, zip(*outputs, strict=True), strict=True):
        actual = np.concatenate(chunks)[:len(expected)].reshape(expected.shape)
        if expected.dtype == bool:
            np.testing.assert_array_equal(actual, expected.astype(np.int32), strict=True, err_msg=name)
        else:
            assert actual.dtype == np.float32
            inactive = ~reference.weights.any(axis=-1)
            np.testing.assert_array_equal(actual[inactive], expected[inactive], err_msg=name)
            if name == 'rgb':
                np.testing.assert_array_equal(actual[~reference.sampled], expected[~reference.sampled])
            finite = np.isfinite(expected)
            np.testing.assert_array_equal(actual[~finite], expected[~finite], err_msg=name)
            ratio = np.zeros(expected.shape)
            target = expected[finite].astype(float)
            ratio[finite] = np.abs(actual[finite] - target) / (1 + np.abs(target))
            worst = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio[worst] <= 16 * np.finfo(np.float32).eps, (name, worst, actual[worst], expected[worst])
        results.append(actual)
    return tri.TriplanarSample(*results)


def compile_program(kernel, data, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *next(kernel.batches(data)),
                                               artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    check(frame(7), [first])
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(*inputs):
        for name, value in zip(kernel.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    return replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.texture.texture_triplanar import kernel as tri

    spec, data = tri.bind(**frame(7))
    kernel = tri.build(spec)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    launch = kernel.simulate_batch if request.param == 'nki' else compile_program(
        kernel, data, tmp_path_factory.mktemp('triplanar'))

    def compare(args):
        current, inputs = tri.bind(**args)
        assert current == spec
        batches = [launch(*batch) for batch in kernel.batches(inputs)]
        assert len(batches) == (inputs.nenv + 127) // 128
        return check(args, batches)

    return compare


def test_signed_faces(run):
    args = frame(1)
    args['normal'][0] = np.tile(np.vstack((np.eye(3), -np.eye(3))), (2, 1))
    args['scale'][0] = [1] * 6 + [-1] * 6
    args['position'][:] = (.125, -.375, .75)
    args['lod'].fill(0)
    result = run(args)
    np.testing.assert_array_equal(result.uv[0, 3, 0], [.375, .75])
    np.testing.assert_array_equal(result.weights[0], np.abs(args['normal'][0]))


def test_oblique(run):
    args = frame(7)
    args['normal'][:, 0] = (2, -3, 6)
    args['sharpness'][:, 0] = 128
    args['texid'][:, 1::2] = 2
    run(args)


def test_replace(run):
    args = frame(7)
    args['lod'].fill(.375)
    before = run(args)
    args['textures'][0][0][:] = (.9, .3, .2)
    args['textures'][1][1][:] = (.25, .875, .75)
    after = run(args)
    np.testing.assert_array_equal(before.uv, after.uv)
    assert np.any(before.rgb != after.rgb) and np.any(before.world_normal != after.world_normal)


def test_invalid(run):
    args = frame(7)
    args['normal'][:, :3] = [(0, 0, 0), (np.nan, 1, 2), (1, -np.inf, 2)]
    args['position'][:, 3, 1] = np.inf
    args['lod'][:, 4] = np.nan
    args['sharpness'][:, 5:8] = [0, -1, np.inf]
    args['scale'][:, 8:10] = [0, np.nan]
    result = run(args)
    assert not result.sampled[:, :10].any() and result.applied[:, 10:].all()


def test_masks_and_fallback(run):
    args = frame(7)
    args['valid'][::2, 1::2] = False
    args['normal_texid'][:, 2:4] = [-1, 5]
    args['texid'][:, 4:6] = [-1, 3]
    args['lod'][:, 6:8] = [0, 1]
    args['textures'][1][0].fill(.5)
    args['textures'][1][1].fill(np.nan)
    assert not run(args).applied.any()


def test_partial_normal_map(run):
    args = frame(1)
    args['scale'] = 1.
    args['sharpness'] = 1.5
    args['normal'][:] = (1, 2, 3)
    args['position'][:] = (.5, .125, .0625)
    args['lod'].fill(0)
    args['textures'][1][0][0, 0] = .5
    args['texid'][:, ::2] = -1
    mixed = run(args)
    assert mixed.applied.all() and not mixed.sampled[:, ::2].any()
    args['normal'][:, ::2] = (1, 0, 0)
    single = run(args)
    assert not single.applied[:, ::2].any() and single.applied[:, 1::2].all()
    np.testing.assert_array_equal(single.world_normal[:, ::2], args['normal'][:, ::2])


def test_tail(run):
    args = frame(129)
    args['valid'][:128:3] = False
    args['normal'][-1] = (-1, 2, 3)
    args['position'][-1] = (1.125, .25, -.5)
    args['texid'][-1] = 2
    result = run(args)
    assert result.sampled[-1].all() and not result.applied[0].any()


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_check(actual, expected, dtype):
    assert actual.dtype == dtype
    reference = np.asarray(expected, np.float64)
    assert actual.shape == reference.shape
    error = np.abs(actual.astype(np.float64) - reference) / (1 + np.abs(reference))
    assert error.max() <= 16 * np.finfo(dtype).eps


def scene(dtype, shape):
    row, col = np.indices((4, 8))
    horizontal, vertical = (col + .5) / 8, (row + .5) / 4
    ramp = np.stack((horizontal, vertical, horizontal * vertical), axis=-1).astype(dtype)
    textures = [[ramp], [np.array([[[.75, .25, 1]]], dtype)]]
    return dict(layout=[[(4, 8)], [(1, 1)]], textures=textures, texid=np.zeros(shape, int),
                normal_texid=np.ones(shape, int), position=np.full((*shape, 3), [.25, .375, .625], dtype),
                normal=np.full((*shape, 3), [2, -3, 6], dtype), scale=1, sharpness=2,
                lod=np.zeros(shape, dtype), valid=np.ones(shape, bool))


@pytest.mark.parametrize('face, pair, mapped', [
    ((1, 0, 0), (.375, .625), (2, 1, -1)), ((-1, 0, 0), (.625, .625), (-2, -1, -1)),
    ((0, 1, 0), (.625, .25), (-1, 2, 1)), ((0, -1, 0), (.375, .25), (-1, -2, -1)),
    ((0, 0, 1), (.25, .375), (1, -1, 2)), ((0, 0, -1), (.75, .375), (-1, -1, -2)),
])
def test_reference_signed_faces(dtype, face, pair, mapped):
    data = scene(dtype, (1,))
    data['normal'][0] = face
    result = sample_texture_triplanar(**data)
    np.testing.assert_array_equal(result.weights, np.abs([face]))
    np.testing.assert_array_equal(result.uv[0, np.argmax(np.abs(face))], pair)
    np.testing.assert_array_equal(result.rgb, [[*pair, math.prod(pair)]])
    reference_check(result.world_normal, np.array([mapped]) / math.sqrt(6), dtype)
    assert result.sampled.item() and result.applied.item()


@pytest.mark.parametrize('sharpness', [1, 2, 128])
def test_constant_flat(dtype, sharpness):
    data = scene(dtype, (2,))
    data['sharpness'] = sharpness
    data['normal'][1] *= np.finfo(dtype).tiny
    data['textures'][0][0][:] = [.25, .5, 1]
    data['textures'][1][0][:] = [.5, .5, 1]
    result = sample_texture_triplanar(**data)
    powers = np.array([2., 3., 6.]) ** sharpness
    reference_check(result.weights, np.tile(powers / powers.sum(), (2, 1)), dtype)
    reference_check(result.weights.sum(axis=-1), [1, 1], dtype)
    reference_check(result.rgb, [[.25, .5, 1]] * 2, dtype)
    reference_check(result.world_normal, np.tile([2, -3, 6], (2, 1)) / 7, dtype)
    assert result.applied.all()


def test_negative_tiles(dtype):
    data = scene(dtype, (2,))
    data['position'][:] = [[-1.25, -.5, -2], [.25, 0, .5]]
    data['scale'] = 2
    result = sample_texture_triplanar(**data)
    np.testing.assert_array_equal(result.uv, np.array([[[0, 0], [0, .5], [.5, 0]]] * 2, dtype), strict=True)
    reference_check(result.weights, np.tile([4, 9, 36], (2, 1)) / 49, dtype)
    samples = np.array([[1 / 16, 1 / 8, 1 / 128], [1 / 16, .5, 1 / 32], [.5, 1 / 8, 1 / 16]])
    reference_check(result.rgb, np.tile([4, 9, 36], (2, 1)) @ samples / 49, dtype)


def filtered(chain, pair, level):
    color = np.zeros(3)
    level = min(max(level, 0), len(chain) - 1)
    for number, image in enumerate(chain):
        height, width = image.shape[:2]
        center = np.array(pair) * [width, height] - .5
        column, row = np.clip(center, 0, [width - 1, height - 1])
        for top, left in np.ndindex(height, width):
            weight = max(0, 1 - abs(number - level)) * max(0, 1 - abs(top - row)) * max(0, 1 - abs(left - column))
            color += image[top, left].astype(float) * weight / (255 if image.dtype == np.uint8 else 1)
    return color


def reference(data, index):
    normal = data['normal'][index].astype(float)
    normal /= math.hypot(*normal)
    scale = float(data['scale'][index])
    point = data['position'][index].astype(float) * scale
    powers = abs(normal) ** float(data['sharpness'][index])
    weights = powers / sum(powers)
    pairs, color, blended = [], np.zeros(3), np.zeros(3)
    level = float(data['lod'][index])
    for axis, pole in enumerate(np.eye(3)):
        pole *= math.copysign(1, normal[axis])
        vertical = np.roll(np.abs(pole), -1)
        horizontal = np.cross(vertical, pole)
        pair = [float(point @ direction) % 1 for direction in (horizontal, vertical)]
        pairs.append(pair)
        color += weights[axis] * filtered(data['textures'][data['texid'][index]], pair, level)
        local = 2 * filtered(data['textures'][data['normal_texid'][index]], pair, level) - 1
        local[:2] *= math.copysign(1, scale)
        vector = np.column_stack((horizontal, vertical, pole)) @ local
        rotation_axis = np.cross(pole, normal)
        sine = math.hypot(*rotation_axis)
        rotation_axis /= sine
        cosine = pole @ normal
        rotated = vector * cosine + np.cross(rotation_axis, vector) * sine
        rotated += rotation_axis * (rotation_axis @ vector) * (1 - cosine)
        blended += weights[axis] * rotated / math.hypot(*rotated)
    return pairs, weights, color, blended / math.hypot(*blended)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_independent_samples(dtype, count):
    shape = (count, 2)
    data = scene(dtype, shape)
    rng = np.random.default_rng(64)
    data['layout'] = [[(4, 5), (2, 3)], [(3, 6), (1, 2)], [(2, 4)]]
    data['textures'] = [[rng.integers(0, 256, (*size, 3), dtype=np.uint8) for size in data['layout'][0]]]
    for chain in data['layout'][1:]:
        data['textures'].append([rng.uniform([.2, .2, .75], [.8, .8, 1], (*size, 3)).astype(dtype) for size in chain])
    data['position'][:] = rng.integers(-256, 257, (*shape, 3)) / 64
    data['normal'][:] = rng.uniform(.1, 3, (*shape, 3)) * rng.choice([-1, 1], (*shape, 3))
    data['scale'] = rng.choice([-.5, 1.25, 2], shape).astype(dtype)
    data['sharpness'] = rng.choice([.5, 1.5, 4], shape).astype(dtype)
    data['lod'][:] = rng.uniform(-.5, 1.5, shape)
    for frame in range(2):
        data['normal_texid'][:] = [1 + frame, 2 - frame]
        data['texid'][:] = [2 * frame, 0]
        data['position'] += .125
        result = sample_texture_triplanar(**data)
        expected = [reference(data, index) for index in np.ndindex(shape)]
        for actual, values in zip(result[:4], zip(*expected, strict=True), strict=True):
            reference_check(actual, np.array(values).reshape(*shape, *np.shape(values[0])), dtype)
        for mask in result[4:]:
            np.testing.assert_array_equal(mask, np.ones(shape, bool), strict=True)


def test_invalid_surfaces(dtype):
    data = scene(dtype, (10,))
    data['normal'][:3] = [[0, 0, 0], [1, np.nan, 0], [np.inf, 0, 1]]
    data['position'][3, 2] = np.inf
    data['valid'][4] = False
    data['lod'][5] = np.nan
    data['scale'] = np.ones(10, dtype)
    data['scale'][6:8] = [0, np.nan]
    data['sharpness'] = np.ones(10, dtype)
    data['sharpness'][8] = -1
    result = sample_texture_triplanar(**data)
    for field in result:
        np.testing.assert_array_equal(field[:-1], np.zeros_like(field[:-1]), strict=True)
    assert result.applied[-1] and result.sampled[-1]


@pytest.mark.parametrize('bad', [None, .5, np.nan])
def test_channel_fallback(dtype, bad):
    data = scene(dtype, (2,))
    data['texid'][0] = -1
    data['textures'][0][0][:] = 0
    data['layout'].append([(1, 1)])
    data['textures'].append([np.full((1, 1, 3), .5 if bad is None else bad, dtype)])
    data['normal_texid'][1] = 3 if bad is None else 2
    result = sample_texture_triplanar(**data)
    np.testing.assert_array_equal(result.sampled, [False, True])
    np.testing.assert_array_equal(result.applied, [True, False])
    np.testing.assert_array_equal(result.rgb, np.zeros((2, 3), dtype), strict=True)
    reference_check(result.world_normal[1], np.array([2, -3, 6]) / 7, dtype)
