"""Scalar light-space and hand-computed projector checks.

Rebind a single projector graph, including the scheduled physical-memory BIR.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.lighting.projector_light.reference import projector_light
from neuron_sim.render.lighting.projector_light.reference import projector_light as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_check(actual, expected, dtype):
    assert actual.dtype == dtype
    reference = np.broadcast_to(np.asarray(expected, np.float64), actual.shape)
    ratio = np.abs(actual.astype(np.float64) - reference) / ((1 + np.abs(reference)) * 16 * np.finfo(dtype).eps)
    assert np.all(ratio <= 1)
    np.testing.assert_array_equal(actual[reference == 0], 0)


def scene(dtype, shape=(1,), count=1, perspective=False):
    def field(value, prefix=shape):
        return np.broadcast_to(np.asarray(value, dtype), (*prefix, *np.shape(value))).copy()

    lights = (shape[0], count)
    projection = np.eye(4)
    projection[2:] = [[0, 0, -2, -3], [0, 0, -1, 0]] if perspective else [[0, 0, -1, -2], [0, 0, 0, 1]]
    return dict(
        pnt=field([0, 0, -2]), normal=field([0, 0, 1]), view=field([0, 0, 1]), valid=np.ones(shape, bool),
        base_rgb=field([0.5, 1, 0.25]), mat_specular=field(0.25), mat_shininess=field(1 / 32),
        light_xpos=field([0, 0, 0], lights), light_xmat=field(np.eye(3), lights),
        light_projection=field(projection, (count,)), light_diffuse=field([2, 1, 3], (count,)),
        light_specular=field([1, 2, 0], (count,)), texture=np.ones((count, 2, 2, 3), dtype),
        depth=np.ones((*lights, 2, 2), dtype), light_valid=np.ones(lights, bool),
    )


@pytest.mark.parametrize('nenv', [1, 129])
@pytest.mark.parametrize('perspective', [False, True])
def test_scalar_moving_pose(dtype, nenv, perspective):
    data = scene(dtype, (nenv, 2, 3), perspective=perspective)
    data['light_xmat'][:] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    data['normal'][:] = data['view'][:] = [1, 0, 0]
    data['pnt'][:] = [-2, 0, 0]
    data['pnt'][..., 1] = [[0.375, -0.125, 0.25], [-0.5, 0.625, -0.75]]
    data['pnt'][..., 2] = [[0.5, -0.25, 0.125], [0.75, -1.25, 2.5]]
    data['light_xpos'][:, 0, 0] = np.arange(nenv) / 512 + 0.125
    data['texture'] = np.arange(18, dtype=dtype).reshape(1, 2, 3, 3) / 16
    for shift in (-0.1875, 0.3125 + 1 / 1024):
        data['light_xpos'][:, 0, 2] = shift
        result = projector_light(**data)
        shape = data['valid'].shape
        clips = np.empty((*shape, 4))
        inside = np.zeros(shape, bool)
        coords = np.zeros((*shape, 2))
        colors = np.zeros((*shape, 3))
        direct = np.zeros_like(colors)
        for index in np.ndindex(shape):
            point = data['pnt'][index].astype(float)
            toward = data['light_xpos'][index[0], 0].astype(float) - point
            distance, down, right = toward
            divisor = distance if perspective else 1
            depth = 2 * distance - 3 if perspective else distance - 2
            clips[index] = right, -down, depth, divisor
            if not (1 <= distance <= 3 and max(abs(right), abs(down)) <= divisor):
                continue
            inside[index] = True
            horizontal, vertical = (1 + right / divisor) / 2, (1 + down / divisor) / 2
            coords[index] = horizontal, vertical
            for row, col in np.ndindex(2, 3):
                delta_col = abs(min(2, max(0, 3 * horizontal - 0.5)) - col)
                delta_row = abs(min(1, max(0, 2 * vertical - 0.5)) - row)
                colors[index] += max(0, 1 - delta_col) * (1 - delta_row) * data['texture'][0, row, col].astype(float)
            cosine = distance / math.hypot(*toward)
            highlight = 0.25 * ((1 + cosine) / 2) ** 2
            direct[index] = colors[index] * [cosine + highlight, cosine + 2 * highlight, 0.75 * cosine]
        np.testing.assert_array_equal(result.projected[..., 0], inside)
        reference_check(result.clip[..., 0, :], clips, dtype)
        reference_check(result.uv[..., 0, :], coords, dtype)
        reference_check(result.pattern_rgb[..., 0, :], colors, dtype)
        reference_check(result.per_light[..., 0, :], direct, dtype)
        reference_check(result.rgb, direct, dtype)


@pytest.mark.parametrize('perspective', [False, True])
def test_clip_planes(dtype, perspective):
    data = scene(dtype, (1, 2048), perspective=perspective)
    data['pnt'][0, :, :2] = (np.indices((32, 64)).reshape(2, -1).T - [16, 32]) / 40
    edge = 2 if perspective else 1
    outside = edge + 0.125
    data['pnt'][0, :14] = [
        [0, 0, -1], [0, 0, -3], [-edge, edge, -2], [edge, -edge, -2],
        [0, 0, -0.875], [0, 0, -3.125], [outside, 0, -2], [-outside, 0, -2],
        [0, outside, -2], [0, -outside, -2], [0, 0, 0], [0, 0, 1], [0, 0, -2], [0, 0, -2],
    ]
    data['valid'][0, 12] = False
    data['normal'][0, 13] *= -1
    result = projector_light(**data)
    expected = np.ones_like(data['valid'])
    expected[0, 4:13] = False
    np.testing.assert_array_equal(result.projected[..., 0], expected)
    np.testing.assert_array_equal(result.texel_rc[~result.projected], -1)
    np.testing.assert_array_equal(result.weights[~result.projected], 0)
    np.testing.assert_array_equal(result.uv[0, 2:4, 0], [[0, 0], [1, 1]])
    np.testing.assert_array_equal(result.texel_rc[0, 2], 0)
    np.testing.assert_array_equal(result.texel_rc[0, 3], 1)
    np.testing.assert_array_equal(result.rgb[0, 4:14], 0)
    assert np.all(result.rgb[0, :4] > 0)
    points = data['pnt'][0].astype(float)
    distance = -points[:, 2]
    bound = distance if perspective else np.ones_like(distance)
    margin = np.minimum.reduce([abs(distance), abs(distance - 1), abs(distance - 3),
                                abs(abs(points[:, 0]) - bound), abs(abs(points[:, 1]) - bound)])
    count = np.count_nonzero(margin < 16 * np.finfo(np.float32).eps * (1 + abs(bound)))
    assert count <= 0.01 * len(points)


def test_behind_orthographic(dtype):
    data = scene(dtype, (1, 256))
    data['light_projection'][0] = np.eye(4)
    data['pnt'][:] = [0, 0, 0.5]
    data['pnt'][0, :, 2] = np.arange(1, 257) / 512
    data['normal'][:] = [0, 0, -1]
    data['pnt'][0, 0] = [0.5, 0, 0]
    data['normal'][0, 0] = [-1, 0, 0]
    result = projector_light(**data)
    assert result.shadow.projected.all()
    assert not result.projected.any()
    np.testing.assert_array_equal(result.pattern_rgb, 0)
    np.testing.assert_array_equal(result.rgb, 0)


def test_pattern_footprint(dtype):
    data = scene(dtype, (1, 3))
    data['texture'] = np.array([[[[0, 0, 0], [255, 0, 0]], [[0, 255, 0], [255, 255, 255]]]], np.uint8)
    data['pnt'][0] = [[-0.5, 0.5, -2], [0.5, -0.5, -2], [-0.25, -0.25, -2]]
    result = projector_light(**data)
    assert result.projected.all()
    np.testing.assert_array_equal(result.texel_rc[0, 2, 0], [[0, 0], [0, 1], [1, 0], [1, 1]])
    reference_check(result.weights[0, 2, 0], [3 / 16, 1 / 16, 9 / 16, 3 / 16], dtype)
    reference_check(result.pattern_rgb[0, :, 0], [[0, 0, 0], [1, 1, 1], [0.25, 0.75, 3 / 16]], dtype)
    np.testing.assert_array_equal(result.rgb[0, 0], 0)


def test_shadow_release_and_overlap(dtype):
    data = scene(dtype, (129,), 2)
    data['texture'] = np.array([[[[1, 0.5, 0]]], [[[0.5, 0, 1]]]], dtype)
    data['light_diffuse'][1] = [4, 0, 2]
    data['light_specular'][1] = [0, 0, 1]
    data['depth'][:, 0] = [[0.25, 0.75], [0.25, 0.25]]
    data['depth'][::2, 1] = 0.125
    data['light_valid'][1::4, 0] = False
    for released in (False, True):
        if released:
            data['depth'][:] = 1
        result = projector_light(**data)
        visibility = np.ones((129, 2))
        if not released:
            visibility[:, 0] = 0.25
            visibility[::2, 1] = 0
        visibility[1::4, 0] = 0
        reference_check(result.shadow.visibility, visibility, dtype)
        expected = visibility[..., None] * [[1.25, 0.75, 0], [1, 0, 0.75]]
        reference_check(result.per_light, expected, dtype)
        reference_check(result.rgb, expected[:, 0] + expected[:, 1], dtype)


def test_off_axis_shadow_bias(dtype):
    data = scene(dtype, perspective=True)
    data['light_xpos'][:] = [0.5, 0.5, 0]
    data['depth'][0, 0] = [[0.625, 0.875], [0.375, 0.25]]
    data['texture'] = np.ones((1, 1, 3, 3), dtype)
    for bias, weight in [(0, 1 / 16), (0.25, 4 / 16)]:
        result = projector_light(**data, bias=bias)
        reference_check(result.uv, [0.375, 0.625], dtype)
        reference_check(result.shadow.visibility, weight, dtype)
        cosine = 2 / math.sqrt(4.5)
        highlight = 0.25 * ((1 + cosine) / 2) ** 2
        reference_check(result.rgb, weight * np.array([cosine + highlight, cosine + 2 * highlight, 0.75 * cosine]),
                        dtype)


def test_independent_light_matrices(dtype):
    data = scene(dtype, (2,), 2)
    matrices = np.broadcast_to(data['light_projection'], (2, 2, 4, 4)).copy()
    matrices[0, 1, 0, 3] = matrices[1, 0, 0, 3] = 0.5
    matrices[1, 1, 0, 3] = -1.25
    data['light_projection'] = matrices
    data['texture'][:, :, 0] = 0
    result = projector_light(**data)
    np.testing.assert_array_equal(result.projected, [[True, True], [True, False]])
    reference_check(result.uv[..., 0], [[0.5, 0.75], [0.75, 0]], dtype)
    reference_check(result.per_light, np.array([[0.5, 1], [1, 0]])[..., None] * [1.25, 1.5, 0.75], dtype)
    reference_check(result.rgb, [[1.875, 2.25, 1.125], [1.25, 1.5, 0.75]], dtype)


def test_camera_matrix_is_not_light_projection(dtype):
    data = scene(dtype)
    data['light_xpos'][..., 0] = 0.5
    data['texture'][:, :, 1] = 0
    result = projector_light(**data)
    reference_check(result.uv, [0.25, 0.5], dtype)
    reference_check(result.pattern_rgb, 1, dtype)
    assert np.all(result.rgb > 0)
    data['light_projection'][0, 0, 3] = 1
    wrong = projector_light(**data)
    reference_check(wrong.uv, [0.75, 0.5], dtype)
    np.testing.assert_array_equal(wrong.rgb, 0)


def test_empty_light_axis(dtype):
    result = projector_light(**scene(dtype, (1, 3), 0))
    assert result.per_light.shape == (1, 3, 0, 3)
    reference_check(result.rgb, 0, dtype)


def frame(nenv):
    args = scene(np.float32, (nenv, 2, 4), 2, perspective=True)
    args['pnt'][:] = [[[0, 0, -2], [.375, -.25, -2], [-.625, .75, -1.5], [1.875, -1.75, -2]],
                      [[2.5, 0, -2], [0, 0, -3.5], [0, .25, -.75], [0, 0, .5]]]
    args['texture'] = (np.arange(36, dtype=np.float32).reshape(2, 2, 3, 3) + 1) / 32
    args['light_diffuse'][1] = [1, 2, .5]
    args['light_xpos'][:, 1, 0] = .25 + np.arange(nenv) / 1024
    args['light_projection'] = np.broadcast_to(args['light_projection'], (nenv, 2, 4, 4)).copy()
    args['mat_shininess'][:, 0, 1] = .021
    args['valid'][1::5, 0, 2] = False
    args['light_valid'][2::7, 1] = False
    return args


def kernel_check(actual, expected):
    from neuron_sim.render.lighting.projector_light import kernel as projector_light

    targets = (*expected[:6], *expected.shadow, *expected[-2:])
    peak = error = 0.
    for name, target in zip(projector_light.BINDING.writes, targets, strict=True):
        value = actual[name]
        assert value.shape == target.shape
        if target.dtype != np.float32:
            assert_array_equal(value, target, err_msg=name)
            continue
        assert value.dtype == np.float32
        assert_array_equal(value[target == 0], 0, err_msg=name)
        delta = abs(value.astype(np.float64) - target)
        ratio = delta / ((1 + abs(target.astype(np.float64))) * 16 * np.finfo(np.float32).eps)
        assert np.all(ratio <= 1), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        peak = max(peak, ratio.max(initial=0))
        error = max(error, delta.max(initial=0))


def unpack(program, data, batches):
    assert len(batches) == (data.nenv + 127) // 128
    actual = {}
    for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True):
        target = getattr(data, name)
        for part in parts:
            assert part.shape[:3] == (128, 1, 8)
            assert part.dtype == (np.float32 if target.dtype == np.float32 else np.int32)
        actual[name] = np.concatenate(parts)[:data.nenv].reshape(target.shape)
    return actual


def compiled(program, data, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled_support.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](program.function, *next(program.batches(data)),
                                               artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA']
    kernel_check(unpack(program, data, [first]), reference(**frame(data.nenv)))
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(*inputs):
        for name, value in zip(program.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for output in outputs:
            output.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(output) for output in outputs)

    return replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.render.lighting.projector_light import kernel as projector_light
    from tests.support import kernel_contract_checks as _testing

    spec, initial = projector_light.bind(**frame(7))
    program = projector_light.build(spec)
    if request.param == 'trn2':
        launch = compiled(program, initial, tmp_path_factory.mktemp('projector'))

    def execute(args):
        layout, data = projector_light.bind(**args)
        assert layout == spec
        if request.param == 'nki':
            with _testing.simulator_only():
                batches = [program.simulate_batch(*batch) for batch in program.batches(data)]
        else:
            batches = [launch(*batch) for batch in program.batches(data)]
        actual = unpack(program, data, batches)
        kernel_check(actual, reference(**args))
        return actual

    return execute


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_overlap_and_switches(run, nenv):
    args = frame(nenv)
    both = run(args)
    assert_array_equal(both['projected'][0, 0, :, 0], True)
    assert_array_equal(both['projected'][0, 1, :, 0], False)
    assert np.all(both['per_light'][0, 0, 0] > 0)
    assert np.any(both['rgb'] > 1)
    args['light_valid'][:, 1] = False
    args['valid'][-1, 0, 2] = False
    single = run(args)
    assert_array_equal(single['rgb'][:, 0, 0], both['per_light'][:, 0, 0, 0])
    assert_array_equal(single['rgb'][-1, 0, 2], 0)


def test_stale_shadow(run):
    args = frame(129)
    args['depth'][:, 0] = [[.25, .875], [.125, .375]]
    args['depth'][:, 1] = .25
    blocked = run(args)
    assert_array_equal(blocked['visibility'][0, 0, 0], [.25, 0])
    args['depth'][-1, 0] = 1
    released = run(args)
    assert_array_equal(released['visibility'][-1, 0, 0], [1, 0])
    assert_array_equal(released['pattern_rgb'], blocked['pattern_rgb'])
    assert np.any(released['rgb'][-1] != blocked['rgb'][-1])
    with pytest.raises(AssertionError, match='visibility'):
        kernel_check(blocked, reference(**args))
    args['bias'] = [0, .5625]
    biased = run(args)
    assert_array_equal(biased['visibility'][0, 0, 0], [.25, 1])


def test_wrong_projection(run):
    args = frame(1)
    correct = run(args)
    args['light_projection'][0, 0, 0, 3] = 1.25
    wrong = run(args)
    assert_array_equal(wrong['uv'][0, 0, 0, 0], [.8125, .5])
    assert np.any(correct['rgb'] != wrong['rgb'])
    with pytest.raises(AssertionError, match='clip'):
        kernel_check(wrong, reference(**frame(1)))
    args['texture'][0] = 0
    dark = run(args)
    assert_array_equal(dark['per_light'][..., 0, :], 0)
    assert_array_equal(dark['per_light'][..., 1, :], correct['per_light'][..., 1, :])


def test_kernel_behind_orthographic(run):
    args = frame(1)
    args['light_projection'][:] = np.eye(4)
    args['pnt'][..., 2] = .5
    behind = run(args)
    assert behind['shadow_projected'].any()
    assert_array_equal(behind['projected'], 0)
    assert_array_equal(behind['texel_rc'], -1)
    args['pnt'][..., 2] = -.5
    front = run(args)
    assert front['projected'].any() and front['rgb'].any()


def test_pose_and_material(run):
    args = frame(129)
    args['light_xmat'][:] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    args['pnt'][:] = [-2, .125, -.3125]
    args['light_xpos'][:, 0, 2] = np.arange(129) / 512
    args['normal'][:] = args['view'][:] = [1, 0, 0]
    args['normal'][:, 1, 0] = [-1, 0, 0]
    args['view'][:, 1, 1] = 0
    args['mat_specular'][:, 1, 2] = 0
    result = run(args)
    assert_array_equal(result['rgb'][:, 1, 0], 0)
    assert_array_equal(result['rgb'][:, 1, 1], result['rgb'][:, 1, 2])
    assert np.any(result['uv'][0] != result['uv'][-1])


def test_inclusive_planes(run):
    args = frame(129)
    args['pnt'][0, 0] = [[-2, 2, -2], [2, -2, -2], [0, 0, -1], [0, 0, -3]]
    projected = reference(**args)
    divisor = projected.clip[..., 3]
    edge = abs(abs(projected.clip[..., :3]) - divisor[..., None]).min(axis=-1)
    count = np.count_nonzero(edge < 16 * np.finfo(np.float32).eps * (1 + abs(divisor)))
    assert 0 < count <= .01 * edge.size
    result = run(args)
    assert_array_equal(result['projected'][0, 0, :, 0], True)
    assert_array_equal(result['uv'][0, 0, :2, 0], [[0, 0], [1, 1]])
    assert_array_equal(result['texel_rc'][0, 0, 0, 0], 0)


def test_invalid_depth_and_bias(run):
    args = frame(7)
    args['depth'][0, 0] = [[np.nan, np.inf], [-.25, .875]]
    args['bias'] = np.zeros((7, 2), np.float32)
    args['bias'][1, 0] = np.nan
    result = run(args)
    assert_array_equal(result['passed'][0, 0, 0, 0], [0, 0, 0, 1])
    assert_array_equal(result['visibility'][0, 0, 0, 0], .25)
    assert_array_equal(result['projected'][1, ..., 0], 0)
    assert_array_equal(result['visibility'][2, 0, 0, 0], 1)


def test_oblique_projection(run):
    args = frame(129)
    args['light_xmat'][:, 0] = [[.8, -.6, 0], [.6, .8, 0], [0, 0, 1]]
    args['light_xpos'][:, 0] = [.125, -.25, .125]
    args['light_projection'][:, 0, 0, 1] = .1875
    args['light_projection'][:, 0, 1, 2] = np.linspace(-.24, .12, 129)
    args['base_rgb'][:, 0, 0] = [.125, .625, .875]
    args['texture'] = np.random.default_rng(177).random((2, 2, 3, 3), dtype=np.float32)
    result = run(args)
    assert np.all(result['projected'][:, 0, 0, 0])
    assert np.all(np.diff(result['uv'][:, 0, 0, 0, 1]) > 0)


@pytest.mark.simulator
@pytest.mark.parametrize('lights', [0, 1])
def test_nki_byte_pattern(lights):
    from neuron_sim.render.lighting.projector_light import kernel as projector_light
    from tests.support import kernel_contract_checks as _testing

    args = scene(np.float32, (1,), lights)
    args['texture'] = np.arange(12 * lights, dtype=np.uint8).reshape(lights, 2, 2, 3)
    with _testing.simulator_only():
        result = projector_light.projector_light(**args)
    actual = dict(zip(projector_light.BINDING.writes, (*result[:6], *result.shadow, *result[-2:]), strict=True))
    kernel_check(actual, reference(**args))
