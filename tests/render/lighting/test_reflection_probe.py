"""Both simulators must reproduce the eight reflection-probe fields from runtime inputs, then analytic box exits, face colors and blend weights for local reflections.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.lighting.reflection_probe.reference import reflection_probe
from tests.support import compiled
from tests.support.chip_probe import resources

COLORS = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]]


def frame(envs=1):
    args = scene(np.float32, (envs, 6), 2)
    args['cubemaps'] = np.random.default_rng(173).random((2, 6, 3, 3, 3), dtype=np.float32)
    args['map_valid'] = np.ones((envs, 2), bool)
    return args


def kernel_check(actual, expected):
    from neuron_sim.render.lighting.reflection_probe import kernel as probe

    worst = 0.
    for name, value, reference in zip(probe.BINDING.writes, actual, expected, strict=True):
        assert value.shape == reference.shape
        if reference.dtype.kind in 'ib':
            assert value.dtype.kind == reference.dtype.kind
            np.testing.assert_array_equal(value, reference, err_msg=name)
            continue
        assert value.dtype == reference.dtype == np.float32
        bound = (1 + np.abs(reference.astype(float))) * 16 * np.finfo('f').eps
        error = np.abs(value.astype(float) - reference) / bound
        peak = error.max(initial=0.)
        assert peak <= 1, (name, peak, np.unravel_index(error.argmax(), error.shape))
        worst = max(worst, peak)
        if name in ('local_hit', 'direction', 'uv', 'weight'):
            np.testing.assert_array_equal(value[expected.face == -1], 0)
        if name in ('weight', 'uv'):
            fixed = (reference == 0) | (reference == 1)
            np.testing.assert_array_equal(value[fixed], reference[fixed])
    np.testing.assert_array_equal(actual.rgb[~expected.sampled], expected.rgb[~expected.sampled])


def compile_program(kernel, inputs, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert report['instructions']['DMA'] == len(kernel.input_names) + len(kernel.output_names)
    gathers = compiler['instruction_counts'](folder).get('GATHER', 0)
    assert gathers == (4 * inputs[-1].shape[2] if 'map_valid' in kernel.input_names else 0)
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.output_names))]

    def replay(*batch):
        for name, value in zip(kernel.input_names, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return first, replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('compiled', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.render.lighting.reflection_probe import kernel as probe

    programs = {}

    def execute(args):
        spec, data = probe.bind(**args)
        expected = reflection_probe(**args)
        if spec not in programs:
            kernel = probe.build(spec)
            programs[spec] = kernel, kernel.simulate_batch if request.param == 'nki' else None
        kernel, launch = programs[spec]
        batches = []
        for inputs in kernel.batches(data):
            if launch is None:
                outputs, launch = compile_program(kernel, inputs, tmp_path_factory.mktemp('probe'))
                programs[spec] = kernel, launch
            else:
                outputs = launch(*inputs)
            batches.append(outputs)
        fields = []
        physical = dict(zip(kernel.output_names, zip(*batches, strict=True), strict=True))
        for name in kernel.writes:
            target = getattr(data, name)
            if name not in physical:
                assert not target.size
                fields.append(target)
                continue
            values = np.concatenate(physical[name])[:data.nenv].reshape(target.shape)
            if target.dtype == bool:
                assert np.isin(values, [0, 1]).all()
            fields.append(values.astype(target.dtype, copy=False))
        result = probe.ReflectionProbe(*fields)
        kernel_check(result, expected)
        return result

    return execute


def test_six_faces_and_swapped_maps(run):
    args = frame()
    args['view'][0] = np.repeat(np.eye(3), 2, axis=0) * np.tile([-1, 1], 3)[:, None] * [1, 1, -1]
    args['map_valid'][:, 1] = False
    initial = run(args)
    np.testing.assert_array_equal(initial.face[0, :, 0], np.arange(6))
    args['cubemaps'][:, [0, 1]] = args['cubemaps'][:, [1, 0]]
    swapped = run(args)
    np.testing.assert_array_equal(swapped.rgb[:, :2], initial.rgb[:, 1::-1])
    with pytest.raises(AssertionError, match='rgb'):
        kernel_check(swapped, initial)


def test_rotated_offset_oblique(run):
    args = frame(7)
    args['probe_xpos'][:] = [4, 5, 6]
    args['probe_xmat'][0] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    args['size'][:] = [2, 1, 1]
    args['pnt'][:] = [3.25, 6.5, 5.75]
    args['capture'][0] = [1.75, -.25, .25]
    args['normal'][:] = [3, 3, 0]
    args['view'][:] = [4, 0, 0]
    args['view'][:, 1:] = [2, -1, 2]
    result = run(args)
    np.testing.assert_array_equal(result.face[:, 0, 0], 2)


def test_moving_boxes_and_capture(run):
    args = frame(7)
    rng = np.random.default_rng(73)
    for name in ('pnt', 'normal', 'view'):
        args[name][:] = rng.uniform(-.45, .45, args[name].shape)
    args['blend'] = [.75, 1.25]
    args['size'][:] = [[1, 1.25, .875], [.75, 1, 1.5]]
    args['probe_xpos'] = rng.uniform(-.2, .2, (7, 2, 3)).astype(np.float32)
    args['capture'] = rng.uniform(-.25, .25, (7, 2, 3)).astype(np.float32)
    before = run(args)
    args['probe_xmat'][1] = [[.6, -.8, 0], [.8, .6, 0], [0, 0, 1]]
    args['probe_xpos'][:, 0, 0] += .5
    args['capture'][:, 1, 2] -= .125
    after = run(args)
    assert np.any(before.face != after.face)
    assert np.any(before.weight != after.weight)


def test_parallel_edges_and_outside(run):
    args = frame()
    args['pnt'][0] = [[1, 0, 0], [1.25, 0, 0], [0, 0, -2], [0, 0, 1], [-1, 1, 0], [0, -1, 0]]
    result = run(args)
    np.testing.assert_array_equal(result.face[0, :, 0], [0, -1, -1, 4, 1, 3])


def test_overlap_and_fallback(run):
    args = frame(3)
    args['probe_xpos'][1, 0] = .5
    args['blend'] = [.5, 1]
    args['pnt'][:, :, 0] = [-1, -.875, 0, .75, 1.5, 2]
    args['fallback'] = np.arange(54, dtype=np.float32).reshape(3, 6, 3) / 54
    result = run(args)
    np.testing.assert_array_equal(result.sampled[0], [False, True, True, True, False, False])


def test_invalid_maps_and_surfaces(run):
    args = frame(7)
    args['cubemaps'][0, 4] = np.nan
    args['map_valid'][1, 1] = False
    args['valid'][2] = False
    args['normal'][3] = 0
    args['view'][4] = np.nan
    args['pnt'][5] = np.inf
    args['view'][6] = 0
    result = run(args)
    np.testing.assert_array_equal(result.weight[0, :, 1], 1)
    np.testing.assert_array_equal(result.rgb[2:], 0)
    args['capture'][:] = [0, 0, 1]
    args['cubemaps'][:] = 1
    np.testing.assert_array_equal(run(args).sampled, False)


def test_byte_bilinear(run):
    args = frame()
    args['cubemaps'] = np.arange(144, dtype=np.uint8).reshape(2, 6, 2, 2, 3)
    args['pnt'][0, :, 0] = [.25, -.5, -.75, .875, -.125, 0]
    args['pnt'][0, :, 1] = .25
    args['view'][0, -1, 2] = -1
    run(args)


@pytest.mark.parametrize('count', [0, 1])
def test_single_pixel_and_empty_set(run, count):
    args = scene(np.float32, (3,), count)
    args['valid'][1] = False
    args['view'][2] = [2, -1, 2]
    result = run(args)
    np.testing.assert_array_equal(result.sampled, [bool(count), False, bool(count)])


def test_dynamic_tail(run):
    args = frame(129)
    index = np.arange(129)
    args['probe_xpos'] = np.zeros((129, 2, 3), np.float32)
    args['probe_xpos'][:, :, 0] = index[:, None]
    args['probe_xmat'] = np.tile(args['probe_xmat'], (129, 1, 1, 1))
    args['capture'] = np.zeros((129, 2, 3), np.float32)
    args['blend'] = [.5, 1.]
    args['pnt'][:, :, 0] = index[:, None] + (index[:, None] % 9) / 16
    before = run(args)
    args['probe_xmat'][::2, 0] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    args['capture'][:, 0, 1] = (index % 5) / 8
    args['map_valid'][::2, 1] = False
    args['valid'][1::3, 2] = False
    args['cubemaps'][1] *= .25
    after = run(args)
    assert after.face[-1, 0, 0] != before.face[-1, 0, 0]
    assert not np.array_equal(after.rgb[-1], after.rgb[0])


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def scene(dtype, shape=(1,), count=1):
    vectors = np.zeros((*shape, 3), dtype)
    vectors[..., 2] = 1
    cubes = np.tile(np.array(COLORS, dtype).reshape(1, 6, 1, 1, 3), (count, 1, 1, 1, 1))
    return dict(pnt=np.zeros_like(vectors), normal=vectors, view=vectors.copy(), valid=np.ones(shape, bool),
                probe_xpos=np.zeros((count, 3), dtype), probe_xmat=np.tile(np.eye(3, dtype=dtype), (count, 1, 1)),
                size=np.ones((count, 3), dtype), capture=np.zeros((count, 3), dtype), blend=0,
                cubemaps=cubes, fallback=np.array([0, 0, 0.5], dtype))


def check(actual, expected, dtype):
    assert actual.dtype == dtype
    expected = np.broadcast_to(np.asarray(expected, float), actual.shape)
    error = np.abs(actual.astype(float) - expected) / ((1 + np.abs(expected)) * 16 * np.finfo(dtype).eps)
    assert error.max() <= 1


def test_six_faces(dtype):
    data = scene(dtype, (1, 2, 3))
    axes = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    data['view'][:] = (axes * [-3, -3, 3]).reshape(1, 2, 3, 3)
    data['size'][:] = [2, 3, 4]
    result = reflection_probe(**data)
    assert result.local_hit.shape == (1, 2, 3, 1, 3)
    assert result.rgb.shape == (1, 2, 3, 3)
    assert result.sampled.dtype == bool and result.face.dtype.kind == 'i'
    np.testing.assert_array_equal(result.sampled, np.ones((1, 2, 3), bool))
    np.testing.assert_array_equal(result.face, np.arange(6).reshape(1, 2, 3, 1))
    np.testing.assert_array_equal(result.uv, 0.5)
    np.testing.assert_array_equal(result.weight, 1)
    check(result.reflected.reshape(6, 3), axes, dtype)
    check(result.local_hit.reshape(6, 3), axes * [2, 3, 4], dtype)
    check(result.direction.reshape(6, 3), axes, dtype)
    check(result.rgb.reshape(6, 3), COLORS, dtype)


def test_rotated_capture_offset(dtype):
    data = scene(dtype)
    data['probe_xpos'][:] = [4, 5, 6]
    data['probe_xmat'][:] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    data['size'][:] = [2, 1, 1]
    data['pnt'][:] = [3.25, 6.5, 5.75]
    data['capture'][:] = [1.75, -0.25, 0.25]
    data['normal'][:] = [3, 3, 0]
    data['view'][:] = [4, 0, 0]
    result = reflection_probe(**data)
    check(result.reflected, [0, 1, 0], dtype)
    check(result.local_hit, [2, 0.75, -0.25], dtype)
    check(result.direction, np.array([1, 4, -2]) / np.sqrt(21), dtype)
    np.testing.assert_array_equal(result.face, 2)
    check(result.uv, [0.625, 0.25], dtype)
    check(result.rgb, COLORS[2], dtype)


def test_oblique_nearest_wall(dtype):
    data = scene(dtype)
    data['view'][:] = [2, -1, 2]
    data['pnt'][:] = [-0.5, 0.125, -0.25]
    result = reflection_probe(**data)
    check(result.reflected, np.array([-2, 1, 2]) / 3, dtype)
    check(result.local_hit, [-1, 0.375, 0.25], dtype)
    check(result.uv, [0.625, 0.3125], dtype)
    np.testing.assert_array_equal(result.rgb, [COLORS[1]])


def test_parallel_on_wall_and_outside(dtype):
    data = scene(dtype, (1, 4))
    data['pnt'][0] = [[1, 0, 0], [1.25, 0, 0], [0, 0, -2], [0, 0, 1]]
    with np.errstate(all='raise'):
        result = reflection_probe(**data)
    np.testing.assert_array_equal(result.local_hit[0, :, 0], [[1, 0, 1], [0, 0, 0], [0, 0, 0], [0, 0, 1]])
    np.testing.assert_array_equal(result.face[..., 0], [[0, -1, -1, 4]])
    np.testing.assert_array_equal(result.rgb[0], [COLORS[0], data['fallback'], data['fallback'], COLORS[4]])


def test_face_filter_uint8(dtype):
    data = scene(dtype)
    data['pnt'][:] = [0.25, 0.25, 0]
    data['cubemaps'] = np.zeros((1, 6, 2, 2, 3), np.uint8)
    data['cubemaps'][0, 4] = [[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [0, 0, 0]]]
    result = reflection_probe(**data)
    check(result.uv, [0.625, 0.375], dtype)
    check(result.rgb, [3 / 16, 9 / 16, 1 / 16], dtype)


def test_overlap_and_fade(dtype):
    data = scene(dtype, (1, 5), 2)
    data['probe_xpos'][1, 0] = 0.5
    data['cubemaps'][0] = [1, 0, 0]
    data['cubemaps'][1] = [0, 1, 0]
    data['blend'] = [0.5, 1]
    data['pnt'][0, :, 0] = [-1, -0.875, 0, 0.75, 1.5]
    result = reflection_probe(**data)
    check(result.weight, [[0, 0], [0.25, 0], [2/3, 1/3], [0.4, 0.6], [0, 0]], dtype)
    check(result.rgb, [[0, 0, 0.5], [0.25, 0, 0.375], [2/3, 1/3, 0], [0.4, 0.6, 0], [0, 0, 0.5]], dtype)
    np.testing.assert_array_equal(result.sampled, [[False, True, True, True, False]])


def test_bad_maps_before_normalization(dtype):
    data = scene(dtype, (3,), 3)
    data['cubemaps'][0, 4] = np.nan
    data['cubemaps'][1] = 0
    data['map_valid'] = np.array([[True, True, False], [True, False, False], [True, True, True]])
    result = reflection_probe(**data)
    np.testing.assert_array_equal(result.weight, [[0, 1, 0], [0, 0, 0], [0, 0.5, 0.5]])
    np.testing.assert_array_equal(result.rgb, [[0, 0, 0], [0, 0, 0.5], [0.5, 0, 0.5]])
    np.testing.assert_array_equal(result.sampled, [True, False, True])
    np.testing.assert_array_equal(result.face, [[-1, 4, -1], [-1, -1, -1], [-1, 4, 4]])


def test_invalid_surface_and_zero_lookup(dtype):
    data = scene(dtype, (7,))
    data['valid'][0] = False
    data['normal'][1] = 0
    data['view'][2] = 0
    data['pnt'][3] = np.inf
    data['view'][4] = np.nan
    data['normal'][5] = np.inf
    data['capture'][:] = [0, 0, 1]
    with np.errstate(all='raise'):
        result = reflection_probe(**data)
    np.testing.assert_array_equal(result.rgb[:6], 0)
    np.testing.assert_array_equal(result.rgb[6], data['fallback'])
    np.testing.assert_array_equal(result.sampled, False)
    np.testing.assert_array_equal(result.face, -1)
    for field in (result.direction, result.local_hit, result.weight, result.uv):
        np.testing.assert_array_equal(field, 0)


def test_map_replacement(dtype):
    data = scene(dtype, (1, 2))
    data['view'][0, 1, 2] = -1
    data['cubemaps'][0, 4] = np.inf
    with np.errstate(all='raise'):
        result = reflection_probe(**data)
    np.testing.assert_array_equal(result.sampled, [[False, True]])
    np.testing.assert_array_equal(result.rgb[0], [data['fallback'], COLORS[5]])
    data['cubemaps'][0, 4] = [2, 3, 4]
    result = reflection_probe(**data)
    np.testing.assert_array_equal(result.sampled, True)
    np.testing.assert_array_equal(result.rgb[0], [[2, 3, 4], COLORS[5]])


def test_empty_probe_set(dtype):
    data = scene(dtype, (1, 2), 0)
    result = reflection_probe(**data)
    assert result.weight.shape == (1, 2, 0)
    np.testing.assert_array_equal(result.sampled, False)
    np.testing.assert_array_equal(result.rgb[0], [data['fallback']] * 2)


def test_dynamic_environments(dtype):
    data = scene(dtype, (129, 2))
    index = np.arange(129)
    data['probe_xpos'] = np.zeros((129, 1, 3), dtype)
    data['probe_xpos'][:, 0, 0] = index
    data['pnt'][:, :, 0] = index[:, None]
    data['blend'] = 1
    for frame in (0, 1):
        offset = ((index + frame) % 9) / 8
        data['pnt'][:, 0, 0] = index + offset
        data['view'][:, 1, 2] = 2 * ((index + frame) % 2) - 1
        result = reflection_probe(**data)
        np.testing.assert_array_equal(result.weight[:, 0, 0], 1 - offset)
        np.testing.assert_array_equal(result.rgb[:, 0, 0], 1 - offset)
        np.testing.assert_array_equal(result.rgb[:, 0, 2], 1 - offset / 2)
        np.testing.assert_array_equal(result.face[:, 1, 0], 5 - (index + frame) % 2)
