"""Independent scalar projection, cone and direct-light checks.

Full-field spotlight checks shared by NKI and the physical BIR replay.

Compile once for trn2 and replay fresh HBM inputs through the allocated program.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.lighting.spotlight_shading.reference import spotlight_shading
from neuron_sim.render.lighting.spotlight_shading.reference import spotlight_shading as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, shape=(1,), count=1):
    lights = (shape[0], count)

    def vectors(value, layout=shape):
        return np.broadcast_to(np.array(value, dtype), (*layout, 3)).copy()

    return dict(
        pnt=vectors([0, 0, 0]), normal=vectors([0, 0, 2]), view=vectors([0, 0, 3]),
        valid=np.ones(shape, bool), base_rgb=vectors([0.5, 0.25, 1]),
        mat_specular=np.full(shape, 0.25, dtype), mat_shininess=np.full(shape, 0.03125, dtype),
        light_xpos=vectors([0, 0, 1], lights), light_xdir=vectors([0, 0, -2], lights),
        light_diffuse=vectors([1, 2, 1], (count,)), light_specular=vectors([1, 0, 2], (count,)),
        inner_angle=np.full(count, 20, dtype), outer_angle=np.full(count, 60, dtype),
        light_matrix=np.broadcast_to(np.eye(4, dtype=dtype), (*lights, 4, 4)).copy(),
        depth=np.ones((*lights, 3, 5), dtype), bias=np.zeros(lights, dtype), light_valid=np.ones(lights, bool),
    )


def unit(vector):
    length = math.hypot(*vector)
    return tuple(value / length for value in vector) if length else (0., 0., 0.)


def scalar(data, index, lamp, thresholds):
    def compare(value, limit):
        if abs(value - limit) < 16 * np.finfo(np.float32).eps * (abs(limit) + 1):
            thresholds.add((*index, lamp))

    key = (index[0], lamp)
    point = data['pnt'][index].tolist()
    source = data['light_xpos'][key].tolist()
    toward = unit([source[channel] - point[channel] for channel in range(3)])
    axis = unit(data['light_xdir'][key].tolist())
    angle = -math.sumprod(axis, toward)
    inner, outer = (math.cos(math.radians(data[name][lamp])) for name in ('inner_angle', 'outer_angle'))
    compare(angle, inner)
    compare(angle, outer)
    if not any(axis) or not any(toward) or angle < outer:
        angular = 0.
    elif angle >= inner:
        angular = 1.
    else:
        blend = (angle - outer) / (inner - outer)
        angular = 3 * blend**2 - 2 * blend**3

    clip = [math.sumprod(row, point + [1.]) for row in data['light_matrix'][key].tolist()]
    divisor = clip[-1]
    compare(divisor, 0.)
    for coord in clip[:3]:
        compare(abs(coord), divisor)
    if divisor <= 0 or max(map(abs, clip[:3])) > divisor:
        return angular, None, 0., [0.] * 3
    depth = data['depth'][key]
    height, width = depth.shape
    col = width * (clip[0] / divisor + 1) / 2 - 0.5
    row = height * (1 - clip[1] / divisor) / 2 - 0.5
    receiver = (clip[2] / divisor + 1) / 2 - float(data['bias'][key])
    taps = []
    visibility = 0.
    for top in (math.floor(row), math.floor(row) + 1):
        for left in (math.floor(col), math.floor(col) + 1):
            rr = max(0, min(height - 1, top))
            cc = max(0, min(width - 1, left))
            stored = float(depth[rr, cc])
            compare(receiver, stored)
            passed = 0 <= stored <= 1 and receiver <= stored
            taps.append((rr, cc, passed))
            if passed:
                visibility += (1 - abs(row - top)) * (1 - abs(col - left))

    normal = unit(data['normal'][index].tolist())
    eye = unit(data['view'][index].tolist())
    half = unit([sum(pair) for pair in zip(eye, toward, strict=True)])
    diffuse = max(0., math.sumprod(normal, toward))
    specular = 0.
    if diffuse and any(eye) and any(half):
        specular = float(data['mat_specular'][index]) * max(0., math.sumprod(normal, half)) ** (
            128 * float(data['mat_shininess'][index]))
    rgb = [angular * visibility * (diffuse * base * color + specular * gloss)
           for base, color, gloss in zip(data['base_rgb'][index].tolist(), data['light_diffuse'][lamp].tolist(),
                                         data['light_specular'][lamp].tolist(), strict=True)]
    return angular, taps, visibility, rgb


def reference_check(data):
    with np.errstate(all='raise'):
        result = spotlight_shading(**data)
    shape = (*data['valid'].shape, len(data['light_diffuse']))
    angular = np.zeros(shape)
    projected = np.zeros(shape, bool)
    visibility = np.zeros(shape)
    indices = np.full((*shape, 4, 2), -1)
    passed = np.zeros((*shape, 4), bool)
    colors = np.zeros((*shape, 3))
    thresholds = set()
    for slot in np.ndindex(shape):
        index, lamp = slot[:-1], slot[-1]
        if not data['valid'][index] or not data['light_valid'][index[0], lamp]:
            continue
        angular[slot], taps, visibility[slot], colors[slot] = scalar(data, index, lamp, thresholds)
        if taps:
            projected[slot] = True
            for tap, (row, col, hit) in enumerate(taps):
                indices[(*slot, tap)] = row, col
                passed[(*slot, tap)] = hit
    shadow = result.shadow
    np.testing.assert_array_equal(shadow.projected, projected, strict=True)
    np.testing.assert_array_equal(shadow.texel_rc, indices, strict=True)
    np.testing.assert_array_equal(shadow.passed, passed, strict=True)
    dtype = data['pnt'].dtype
    if dtype == np.float32:
        assert len(thresholds) <= angular.size * 0.01
    for actual, expected in ((result.angular, angular), (shadow.visibility, visibility),
                             (result.per_light, colors), (result.rgb, colors.sum(axis=-2))):
        assert actual.dtype == dtype and actual.shape == expected.shape
        error = np.abs(actual.astype(float) - expected) / (1 + np.abs(expected))
        ratio = error.max(initial=0) / (16 * np.finfo(dtype).eps)
        assert ratio <= 1
        assert not actual[expected == 0].any()
    return result


def test_cone_regions(dtype):
    data = scene(dtype, (1, 4))
    data['pnt'][0] = [[0.125, 0, 0], [0.625, 0, 0], [0.875, 0, 0.625], [0, 0, 0.75]]
    data['normal'][0, 3] *= -1
    result = reference_check(data)
    assert result.shadow.projected.all()
    assert 0 < result.angular[0, 1, 0] < 1
    np.testing.assert_array_equal(result.angular[0, [0, 2, 3], 0], [1, 0, 1])
    assert not result.rgb[0, 2:].any()


def test_shared_pixel_depth_layers(dtype):
    data = scene(dtype, count=3)
    data['depth'] = np.zeros((1, 3, 2, 4), dtype)
    data['depth'][0, 1, 0, 1] = 1
    data['depth'][0, 2] = 1
    data['light_diffuse'][:] = np.eye(3)
    result = reference_check(data)
    np.testing.assert_array_equal(result.shadow.visibility, [[0, 0.25, 1]])
    np.testing.assert_array_equal(result.rgb, [[0.3125, 0.0625, 1.625]])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_moving_lights(dtype, nenv):
    data = scene(dtype, (nenv, 2, 2), 2)
    data['pnt'][:] = [[[-0.375, 0.25, 0], [0.5, -0.375, 0.25]], [[0.25, 0.5, -0.25], [0.125, -0.25, 0]]]
    data['light_xdir'][:, 1] = [1, -0.25, -2]
    data['inner_angle'][1] = 10
    data['outer_angle'][1] = 70
    data['light_matrix'][:, 1, 3, 2] = -0.5
    data['light_matrix'][:, 1, 1, 3] = 0.0625
    data['bias'][:, 1] = 0.125
    data['depth'][:] = np.where(np.indices(data['depth'].shape).sum(axis=0) % 3, 0.44, 0.8)
    data['light_valid'][3::5, 1] = False
    data['valid'][2::7, 0, 0] = False
    data['light_xpos'][:, 0, 0] = (np.arange(nenv) % 13 - 6) / 16
    before = reference_check(data)
    data['light_xpos'][:, 0, 0] += 0.375
    data['light_matrix'][:, 0, 0, 3] -= 0.375
    after = reference_check(data)
    assert np.any(before.per_light[..., 0, :] != after.per_light[..., 0, :])
    np.testing.assert_array_equal(before.per_light[..., 1, :], after.per_light[..., 1, :])


def test_projection_rejection(dtype):
    data = scene(dtype, count=5)
    data['light_matrix'][0, :3, :3, 3] = 1.25 * np.eye(3)
    data['light_matrix'][0, 3, 3, 3] = -1
    result = reference_check(data)
    np.testing.assert_array_equal(result.shadow.projected, [[False] * 4 + [True]])
    np.testing.assert_array_equal(result.rgb, [[0.75, 0.5, 1.5]])


def test_hard_cone(dtype):
    data = scene(dtype, (1, 2))
    data['inner_angle'][:] = data['outer_angle'][:] = 30
    data['pnt'][0, 1, 0] = 0.75
    np.testing.assert_array_equal(reference_check(data).angular[..., 0], [[1, 0]])


def test_behind_emitter(dtype):
    data = scene(dtype, (1, 2))
    data['light_xpos'][:] = [0, 0, 0]
    data['pnt'][0] = [[0, 0, 0.5], [0, 0, -0.5]]
    data['normal'][0] = [[0, 0, -1], [3, 0, 4]]
    data['view'][0, 1] = [4, 0, 3]
    data['base_rgb'][:] = 0
    result = reference_check(data)
    np.testing.assert_array_equal(result.angular[..., 0], [[0, 1]])
    assert result.rgb[0, 1, 2] > 0


def test_degenerate_vectors(dtype):
    data = scene(dtype, (1, 4), 2)
    data['light_xdir'][0, 1] = 0
    data['light_xpos'][0, 0, 2] = 0.5
    data['pnt'][0, 0, 2] = 0.5
    data['normal'][0, 1] = 0
    data['view'][0, 2:] = [[0, 0, 0], [0, 0, -1]]
    data['mat_shininess'][:] = 0
    np.testing.assert_array_equal(reference_check(data).rgb[0], [[0] * 3] * 2 + [[0.5, 0.5, 1]] * 2)


def test_masked_records(dtype):
    data = scene(dtype, (2, 2))
    data['valid'][0, 0] = False
    data['pnt'][0, 0] = np.nan
    data['light_valid'][1] = False
    data['light_xdir'][1] = np.nan
    reference_check(data)


def test_no_lights(dtype):
    reference_check(scene(dtype, (7, 2), 0))


@pytest.mark.parametrize(('inner', 'outer'), [(-1, 20), (60, 30), (10, 91)])
def test_invalid_cone(dtype, inner, outer):
    data = scene(dtype)
    data.update(inner_angle=inner, outer_angle=outer)
    with pytest.raises(ValueError, match='inner_angle'):
        spotlight_shading(**data)


def frame(nenv):
    args = scene(np.float32, (nenv, 2, 4), 2)
    args['pnt'][:] = [[[0, 0, 0], [.625, 0, 0], [-.875, .25, .5], [.25, -.375, .25]],
                      [[-.375, .5, -.25], [.375, .25, 0], [1.25, 0, 0], [0, 0, 0]]]
    args['valid'][:, 1, 3] = False
    args['pnt'][:, 1, 3] = np.nan
    args['base_rgb'][:, 1, 3] = np.nan
    args['base_rgb'][:, :, :, 0] = (np.arange(nenv)[:, None, None] + 1) / 128
    args['normal'][:, 1, 1] = [1, 0, 2]
    args['view'][:, 1] = [1, 0, 2]
    args['mat_shininess'][:, 1] = 2.5 / 128
    args['light_xpos'][:, 1] = [.375, -.125, 1.5]
    args['light_xdir'][:, 1] = [-.5, .25, -2]
    args['light_diffuse'][1] = [2, .25, .5]
    args['light_specular'][1] = [0, .75, 1]
    args['inner_angle'][1] = 10
    args['outer_angle'][1] = 70
    args['light_matrix'][:, 1, 0, 3] = .125
    args['light_matrix'][:, 1, 3, 2] = -.5
    args['bias'][:, 1] = .125
    args['light_valid'][3::5, 1] = False
    args['depth'][:] = np.where(np.indices(args['depth'].shape).sum(axis=0) % 3, .81, .19)
    return args


def kernel_check(actual, expected):
    from neuron_sim.render.lighting.spotlight_shading import kernel

    for name, value, target in zip(kernel.BINDING.writes, actual,
                                   (expected.angular, *expected.shadow, expected.per_light, expected.rgb), strict=True):
        assert value.shape == target.shape
        if target.dtype != np.float32:
            assert_array_equal(value, target, err_msg=name)
            continue
        assert value.dtype == np.float32
        assert_array_equal(value[target == 0], 0, err_msg=name)
        if name in ('angular', 'visibility'):
            assert_array_equal(value[target == 1], 1, err_msg=name)
        if target.size:
            assert_array_equal(np.isnan(value), np.isnan(target))
            assert_array_equal(np.isposinf(value), np.isposinf(target))
            assert_array_equal(np.isneginf(value), np.isneginf(target))
            finite = np.isfinite(target)
            error = np.zeros(target.shape)
            expected_float = target[finite].astype(float)
            error[finite] = np.abs(value[finite] - expected_float) / (1 + np.abs(expected_float))
            ratio = error / (16 * np.finfo(np.float32).eps)
            index = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio[index] <= 1, (name, index, value[index], target[index])
    return kernel.SpotlightShading(actual[0], kernel.shadow_filter.ShadowFilter(*actual[1:5]), *actual[5:])


def compare(args, batches, group=1):
    nenv = len(args['valid'])
    assert len(batches) == (nenv + 128 * group - 1) // (128 * group)
    fields = []
    shape = args['valid'].shape
    tails = ((2,), (2,), (2,), (2, 4, 2), (2, 4), (2, 3), (3,))
    for index, (parts, tail) in enumerate(zip(zip(*batches, strict=True), tails, strict=True)):
        for part in parts:
            assert part.shape == (128, group, 8, np.prod(tail))
            assert part.dtype == (np.int32 if index in (2, 3, 4) else np.float32)
        fields.append(np.concatenate(parts).reshape(-1, *shape[1:], *tail)[:nenv])
    return kernel_check(fields, reference(**args))


def runner(model, program, launch):
    from neuron_sim.render.lighting.spotlight_shading import kernel

    def run(args):
        spec, data = kernel.bind(**args)
        assert spec == model
        return compare(args, [launch(*batch) for batch in program.batches(data)], program.G)

    return run


class Cases:
    @pytest.mark.parametrize('nenv', [1, 7, 129])
    def test_light_order(self, run, nenv):
        args = frame(nenv)
        before = run(args)
        for name in ('light_xpos', 'light_xdir', 'depth', 'light_matrix', 'bias', 'light_valid'):
            args[name] = args[name][:, ::-1]
        for name in ('inner_angle', 'outer_angle', 'light_diffuse', 'light_specular'):
            args[name] = args[name][::-1]
        after = run(args)
        assert_array_equal(before.per_light, after.per_light[..., ::-1, :])
        assert_array_equal(before.rgb, after.rgb)
        assert np.any(before.per_light != after.per_light)

    @pytest.mark.parametrize('light', [0, 1])
    def test_tail_occlusion(self, run, light):
        args = frame(129)
        args['light_valid'][-1] = True
        args['depth'][-1, light] = 1
        before = run(args)
        args['depth'][-1, light] = 0
        after = run(args)
        assert_array_equal(before.rgb[:-1], after.rgb[:-1])
        assert_array_equal(before.per_light[..., 1-light, :], after.per_light[..., 1-light, :])
        assert np.any(before.rgb[-1] != after.rgb[-1])

    @pytest.mark.parametrize('change', ['cone', 'axis', 'camera', 'matrix', 'maps', 'pose'])
    def test_rebind(self, run, change):
        args = frame(7)
        before = run(args)
        if change == 'cone':
            args.update(inner_angle=25., outer_angle=25.)
        elif change == 'axis':
            args['light_xdir'][:, 0] = [1, 0, 1]
        elif change == 'camera':
            args['view'][:, 0] = [3, 4, 1]
        elif change == 'matrix':
            args['light_matrix'][:, 0, 0, 3] = -.5
        elif change == 'maps':
            args['depth'] = args['depth'][:, ::-1]
        else:
            args['light_xpos'][:, 1, 0] -= .5
        after = run(args)
        assert np.any(before.rgb != after.rgb)
        if change in ('camera', 'maps', 'matrix'):
            assert_array_equal(before.angular, after.angular)
        if change not in ('maps', 'matrix'):
            assert_array_equal(before.shadow.visibility, after.shadow.visibility)

    @pytest.mark.parametrize('divisor', [-1., 0., 1.])
    def test_clip_edges(self, run, divisor):
        args = frame(7)
        args['pnt'][:, 0] = [[-1, 1, -1], [1, -1, 1], [1.01, 0, 0], [0, 0, 0]]
        args['light_matrix'][:, 0, 3, 3] = divisor
        args['depth'][:, 0] = .5
        result = run(args)
        assert_array_equal(result.shadow.projected[0, 0, :, 0], [divisor > 0, divisor > 0, False, divisor > 0])
        assert_array_equal(result.shadow.passed[0, 0, 3, 0], divisor > 0)

    def test_degenerate(self, run):
        args = frame(7)
        args['depth'][:] = 1
        args['light_xdir'][:, 1] = 0
        args['pnt'][:, 0, 1] = [0, 0, 1]
        args['normal'][:, 0, 2] = 0
        args['normal'][:, 1, 0] *= -1
        args['view'][:, 0, 0] = [0, 0, -1]
        args['view'][:, 0, 3] = 0
        args['mat_shininess'][:] = 0
        result = run(args)
        assert_array_equal(result.angular[..., 1], 0)
        assert_array_equal(result.rgb[:, 0, 1:3], 0)
        assert_array_equal(result.rgb[:, 0, 0], args['base_rgb'][:, 0, 0] * args['light_diffuse'][0])

    def test_hard_boundary(self, run):
        args = frame(7)
        args.update(inner_angle=[0, 90], outer_angle=[0, 90])
        args['light_xpos'][:, 1] = [1, 0, 0]
        args['light_xdir'][:, 1] = [0, 0, -1]
        assert_array_equal(run(args).angular[0, 0, 0], [1, 1])

    def test_dynamic_angles(self, run):
        args = frame(129)
        env = np.arange(129)[:, None]
        args['inner_angle'] = (env % 21) + [3, 8]
        args['outer_angle'] = (env % 17) + [52, 62]
        args['light_xpos'][:, 0, 0] = (env[:, 0] % 13 - 6) / 16
        args['view'][:, 1, :, 1] = (env % 11 - 5) / 8
        result = run(args)
        assert np.unique(result.angular[:, 0, 1, 0]).size > 10

    def test_shared_texel(self, run):
        args = frame(1)
        args['light_matrix'][:] = np.eye(4)
        args['depth'][:] = 0
        args['depth'][0, 0, 1, 2] = .5
        result = run(args)
        assert_array_equal(result.shadow.visibility[0, 0, 0], [1, 0])
        assert_array_equal(result.rgb[0, 0, 0], [.25 + 1/128, .5, 1.5])

    def test_depth_neighbors(self, run):
        args = frame(7)
        center = np.float32(.5)
        args['depth'][0, 0, 1:3, 2:4] = [[np.nextafter(center, 0), center], [np.nextafter(center, 1), .25]]
        result = run(args)
        assert_array_equal(result.shadow.passed[0, 0, 0, 0], [0, 1, 1, 0])
        assert_array_equal(result.per_light[0, 0, 0, 0], 0)

    def test_masked(self, run):
        args = frame(7)
        args['light_valid'][0] = False
        args['light_xdir'][0] = np.nan
        args['depth'][1, 0, 1] = np.nan
        args['light_matrix'][2, 1] = np.inf
        args['bias'][4, 0] = np.nan
        args['valid'][5] = False
        args['view'][5] = np.nan
        assert_array_equal(run(args).rgb[[0, 5]], 0)


@pytest.mark.simulator
class TestNKI(Cases):
    @pytest.fixture(scope='class')
    @classmethod
    def run(cls):
        from neuron_sim.render.lighting.spotlight_shading import kernel

        model, _ = kernel.bind(**frame(1))
        program = kernel.build(model)
        return runner(model, program, program.simulate_batch)


@pytest.mark.simulator
@pytest.mark.parametrize('count', [0, 1, 3])
def test_public_result(count):
    from neuron_sim.render.lighting.spotlight_shading import kernel

    args = scene(np.float32, (7,), count)
    result = kernel.spotlight_shading(**args)
    assert result.shadow.projected.dtype == result.shadow.passed.dtype == np.bool_
    kernel_check((result.angular, *result.shadow, result.per_light, result.rgb), reference(**args))
    assert_array_equal(result.rgb[0], np.array([.75, .5, 1.5]) * count)


@pytest.mark.simulator
def test_groups():
    from neuron_sim.render.lighting.spotlight_shading import kernel

    args = frame(129)
    model, data = kernel.bind(**args)
    program = kernel.build(model, G=2)
    compare(args, [program.simulate_batch(*batch) for batch in program.batches(data)], 2)


@pytest.mark.simulator
def test_wrong_diffuse_port(monkeypatch):
    from neuron_sim.render.lighting.spotlight_shading import kernel

    emit = kernel.emit

    def wrong_color(cx, model):
        cx.fields['light_diffuse'] = cx.fields['light_specular']
        emit(cx, model)

    monkeypatch.setattr(kernel, 'emit', wrong_color)
    args = frame(7)
    model, data = kernel.bind(**args)
    program = kernel.build(model)
    actual = program.simulate_batch(*next(program.batches(data)))
    with pytest.raises(AssertionError, match='per_light'):
        compare(args, [actual])


@pytest.mark.simulator
@pytest.mark.parametrize('inner,outer', [(-1, 30), (50, 40), (30, 91)])
def test_bad_angles(inner, outer):
    from neuron_sim.render.lighting.spotlight_shading import kernel

    args = frame(1)
    args.update(inner_angle=inner, outer_angle=outer)
    with pytest.raises(ValueError, match='inner_angle'):
        kernel.bind(**args)


@pytest.mark.compiled
class TestCompiled(Cases):
    @pytest.fixture(scope='class')
    @classmethod
    def run(cls, tmp_path_factory):
        from nki import _config

        from neuron_sim.runtime import conv as _conv
        from neuron_sim.render.lighting.spotlight_shading import kernel

        folder = tmp_path_factory.mktemp('spotlight')
        compile_trn2 = compiled_support.namespace()['compile_trn2']
        args = frame(7)
        model, data = kernel.bind(**args)
        program = kernel.build(model)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
            neff, first = compile_trn2(program.function, *next(program.batches(data)), artifacts_dir=str(folder),
                                       simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= program.sbuf_peak <= _conv.CAPACITY
        assert stats['instructions']['DMA'] == program.instructions['DMA']
        compare(args, [first])
        work = folder / 'sg00'
        graph, = work.glob('bir_debug.*after-hbm_usage*.json')
        driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
        outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

        def replay(*batch):
            for name, value in zip(program.reads, batch, strict=True):
                np.save(work / f'{name}.npy', value)
            for output in outputs:
                output.unlink()
            subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                            '--enable-check-outputs=false', f'--program-dir={folder}',
                            f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True)
            return tuple(np.load(output) for output in outputs)

        return runner(model, program, replay)
