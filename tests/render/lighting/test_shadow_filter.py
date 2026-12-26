"""Exact, hand-computed shadow-map footprints and visibility fractions.

Check light-space footprints, comparison order and independent batch lanes.

Replay one physical trn2 program with independent runtime shadow maps.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.lighting.shadow_filter.reference import shadow_filter
from neuron_sim.render.lighting.shadow_filter.reference import shadow_filter as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def query(dtype, points, grid, bias=0):
    result = shadow_filter(
        np.array([points], dtype), np.eye(4, dtype=dtype)[None], np.array([grid], dtype), bias,
        np.ones((1, len(points)), bool),
    )
    assert result.visibility.dtype == dtype
    assert result.projected.dtype == result.passed.dtype == np.bool_
    assert result.texel_rc.dtype.kind == 'i'
    return result


def test_compare_before_filter(dtype):
    result = query(dtype, [(0, 0, 0), (-0.5, 0.5, 0), (0, -0.5, 0)], [[0, 1], [0, 0]])
    assert_array_equal(result.projected, True)
    assert_array_equal(result.texel_rc[0, 0, 0], [[0, 0], [0, 1], [1, 0], [1, 1]])
    assert_array_equal(result.passed[0, :, 0], [[0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]])
    assert_array_equal(result.visibility[0, :, 0], [0.25, 0, 0])


@pytest.mark.parametrize(('point', 'texel', 'lit'), [
    ((-1, 1, 0), (0, 0), True), ((1, 1, 0), (0, 2), False),
    ((-1, -1, 0), (1, 0), False), ((1, -1, 0), (1, 2), True),
])
def test_clamped_corners(dtype, point, texel, lit):
    result = query(dtype, [point], [[1, 0, 0], [0, 0, 1]])
    assert_array_equal(result.projected, True)
    assert_array_equal(result.texel_rc[0, 0, 0], [texel] * 4)
    assert_array_equal(result.passed, lit)
    assert_array_equal(result.visibility, float(lit))


def test_rectangular_ramp(dtype):
    ramp = [[0, 1/8, 2/8, 3/8], [2/8, 3/8, 4/8, 5/8]]
    result = query(dtype, [(3/8, 1/4, 1/4), (5/8, 1/4, 0), (1/2, 0, -1/4)], ramp)
    assert_array_equal(result.projected, True)
    assert_array_equal(result.texel_rc[0, :, 0], [[[0, 2], [0, 3], [1, 2], [1, 3]]] * 3)
    assert_array_equal(result.passed[0, :, 0], [[0, 0, 0, 1], [0, 0, 1, 1], [0, 1, 1, 1]])
    assert_array_equal(result.visibility[0, :, 0], [1/16, 1/4, 3/4])


def test_bias_and_equality(dtype):
    result = shadow_filter(np.zeros((1, 3), dtype), np.tile(np.eye(4, dtype=dtype), (3, 1, 1)),
                           np.array([[[3/8, 1/2]]] * 3, dtype), [1/8, 0, -1/8], np.array([True]))
    assert_array_equal(result.passed[0], [[1, 1, 1, 1], [0, 1, 0, 1], [0, 0, 0, 0]])
    assert_array_equal(result.visibility, [[1, 0.5, 0]])


def test_precision_at_depth_threshold(dtype):
    below = np.nextafter(dtype(0.5), dtype(0))
    result = query(dtype, [(0.25, 0.25, 0)], [[below, 0.5], [below, below]])
    assert_array_equal(result.passed[0, 0, 0], [0, 1, 0, 0])
    assert_array_equal(result.visibility, 9/16)


def test_perspective_and_back_projection(dtype):
    matrix = np.array([[[1, 0, 0, 1], [0, 1, 0, -1], [0, 0, 0, 1], [0, 0, 1, 0]]], dtype)
    points = np.array([[[0, 2, 2], [0, 2, -2], [-1, 1, 0], [0, 2, 4]]], dtype)
    result = shadow_filter(points, matrix, np.array([[[0, 5/8], [0, 0]]], dtype), 0, np.ones((1, 4), bool))
    assert_array_equal(result.projected[0, :, 0], [1, 0, 0, 1])
    assert_array_equal(result.texel_rc[0, 0, 0], [[0, 1], [0, 1], [1, 1], [1, 1]])
    assert_array_equal(result.texel_rc[0, 1:3], -1)
    assert_array_equal(result.passed[0, 3, 0], [0, 1, 0, 0])
    assert_array_equal(result.visibility[0, :, 0], [0, 0, 0, 9/16])


def test_clip_and_invalid_points(dtype):
    outside = [(0, 0, 2), (0, 0, -2), (1.25, 0, 0), (-1.25, 0, 0), (0, 2, 0), (0, -2, 0),
               (np.nan, 0, 0), (0, np.inf, 0)]
    result = query(dtype, [(0, 0, -1), (0, 0, 1), *outside], [[1]])
    assert_array_equal(result.projected[0, :, 0], [1, 1] + [0] * 8)
    assert_array_equal(result.texel_rc[0, 2:], -1)
    assert_array_equal(result.passed[0, 2:], False)
    assert_array_equal(result.visibility[0, :, 0], [1, 1] + [0] * 8)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf, -0.125, 1.125])
def test_invalid_depth_keeps_weight_zero(dtype, bad):
    result = query(dtype, [(0, 0, -1)], [[bad, 0], [1, 1]], bias=0.25)
    assert_array_equal(result.projected, True)
    assert_array_equal(result.passed[0, 0, 0], [0, 1, 1, 1])
    assert_array_equal(result.visibility, 0.75)


def test_disabled_samples_and_lights(dtype):
    matrices = np.tile(np.eye(4, dtype=dtype), (4, 1, 1))
    matrices[2, 1, 0] = np.nan
    result = shadow_filter(np.zeros((1, 2, 3), dtype), matrices, np.ones((4, 1, 1), dtype),
                           [0, 0, 0, np.nan], np.array([[True, False]]), light_valid=[True, False, True, True])
    assert_array_equal(result.projected, [[[1, 0, 0, 0], [0, 0, 0, 0]]])
    assert_array_equal(result.visibility, result.projected)
    assert_array_equal(result.texel_rc[~result.projected], -1)
    assert_array_equal(result.passed[~result.projected], False)


@pytest.mark.parametrize('nenv', [7, 129])
def test_environment_and_light_swap(dtype, nenv):
    points = np.zeros((nenv, 1, 2, 3), dtype)
    valid = np.ones(points.shape[:-1], bool)
    matrices = np.tile(np.eye(4, dtype=dtype), (nenv, 2, 1, 1))
    matrices[:, :, 0, 3] = [-0.5, 0.5]
    matrices[1, :, 0, 3] = [0.5, -0.5]
    maps = np.tile(np.array([[[1, 0]], [[0, 1]]], dtype), (nenv, 1, 1, 1))
    maps[-1, 0] = 0
    expected = np.ones((*valid.shape, 2), dtype)
    expected[1] = 0
    expected[-1, ..., 0] = 0
    first = shadow_filter(points, matrices, maps, 0, valid)
    maps[:] = maps[:, ::-1].copy()
    second = shadow_filter(points, matrices, maps, 0, valid)
    assert_array_equal(first.visibility, expected)
    expected[:] = 0
    expected[1] = 1
    assert_array_equal(second.visibility, expected)


def test_no_lights(dtype):
    result = shadow_filter(np.zeros((1, 2, 3), dtype), np.empty((0, 4, 4), dtype),
                           np.empty((0, 2, 3), dtype), 0, np.ones((1, 2), bool))
    assert result.visibility.shape == result.projected.shape == (1, 2, 0)
    assert result.texel_rc.shape == (1, 2, 0, 4, 2)
    assert result.passed.shape == (1, 2, 0, 4)


def check(actual, expected):
    for field in expected._fields:
        value, target = getattr(actual, field), getattr(expected, field)
        assert value.shape == target.shape
        if field != 'visibility':
            assert_array_equal(value, target, err_msg=field)
    assert actual.visibility.dtype == np.float32
    assert_array_equal(actual.visibility[~expected.projected], 0.)
    if expected.visibility.size:
        target = expected.visibility.astype(np.float64)
        ratio = np.abs(actual.visibility - target) / (1 + np.abs(target))
        assert ratio.max() <= 16 * np.finfo(np.float32).eps
    return actual


def run(*args, **kwargs):
    from neuron_sim.render.lighting.shadow_filter import kernel

    actual = kernel.shadow_filter(*args, **kwargs)
    assert actual.projected.dtype == actual.passed.dtype == np.bool_
    assert actual.texel_rc.dtype == np.int32
    return check(actual, reference(*args, **kwargs))


def scene(nenv):
    points = np.array([[0, 0, 0], [-.75, .5, 0], [.375, .25, -.25], [-1, 1, -1], [1, -1, 1],
                       [1.5, 0, 0], [.1, -.3, .2], [0, 0, 0]], np.float32)
    points = np.tile(points, (nenv, 1, 1)).reshape(nenv, 2, 4, 3)
    matrices = np.tile(np.eye(4, dtype=np.float32), (nenv, 2, 1, 1))
    matrices[:, 1, 0, 3] = .25
    matrices[:, 1, 3, 2] = .25
    matrices[-1, 0, 1, 3] = -.25
    maps = np.tile(np.array([[[0, .375, .5, 1], [1, .25, 0, .75]],
                             [[.625, 0, 1, .5], [.25, 1, .5, 0]]], np.float32), (nenv, 1, 1, 1))
    maps[1::2] = 1 - maps[1::2]
    maps[-1, 1] = 1
    valid = np.ones(points.shape[:-1], bool)
    valid[:, 1, 3] = False
    active = np.ones((nenv, 2), bool)
    active[2::5, 0] = False
    return dict(pnt=points, light_matrix=matrices, depth=maps, bias=np.array([0., .125], np.float32),
                valid=valid, light_valid=active)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_lanes(nenv):
    run(**scene(nenv))


@pytest.mark.simulator
def test_two_environments_per_partition():
    from neuron_sim.render.lighting.shadow_filter import kernel

    args = scene(129)
    spec, data = kernel.bind(**args)
    result = kernel.build(spec, G=2).simulate(data)
    check(result, reference(**args))


@pytest.mark.simulator
def test_step():
    points = np.array([[[0, 0, 0], [-.5, .5, 0], [.25, .25, 0]]], np.float32)
    result = run(points, np.eye(4)[None], np.array([[[0, 1], [0, 0]]]), 0, np.ones((1, 3), bool))
    assert_array_equal(result.texel_rc[0, 0, 0], [[0, 0], [0, 1], [1, 0], [1, 1]])
    assert_array_equal(result.passed[0, 0, 0], [0, 1, 0, 0])
    assert_array_equal(result.visibility.ravel(), [.25, 0, 9/16])


@pytest.mark.simulator
@pytest.mark.parametrize('bias,expected', [(.125, 1.), (0, .5), (-.125, 0.)])
def test_threshold(bias, expected):
    result = run(np.zeros((1, 3), np.float32), np.eye(4)[None], np.array([[[.375, .5]]]), bias, np.ones(1, bool))
    assert_array_equal(result.visibility, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf, -.25, 1.125])
def test_invalid_inputs(bad):
    args = scene(7)
    args['depth'][0, 0, 0, 1] = bad
    args['pnt'][1, 0, 0, 2] = bad
    args['light_matrix'][3, 0, 2, 0] = bad
    args['bias'] = np.zeros((7, 2), np.float32)
    args['bias'][4, 1] = bad
    result = run(**args)
    assert not result.passed[0, 0, 0, 0, 0]


@pytest.mark.simulator
def test_perspective():
    matrix = np.eye(4, dtype=np.float32)[None]
    matrix[0, 2:] = [[0, 0, 0, 1], [0, 0, 1, 0]]
    points = np.array([[[1, 1, 2], [0, 0, 0], [0, 0, -1], [1, 1, 4]]], np.float32)
    result = run(points, matrix, np.array([[[0, .625], [0, 0]]]), 0, np.ones((1, 4), bool))
    assert_array_equal(result.projected.ravel(), [1, 0, 0, 1])
    assert_array_equal(result.visibility.ravel(), [0, 0, 0, 9/16])


@pytest.mark.simulator
def test_empty_lights():
    result = run(np.zeros((7, 2, 3), np.float32), np.empty((0, 4, 4)), np.empty((0, 2, 4)), 0, np.ones((7, 2), bool))
    assert result.texel_rc.shape == (7, 2, 0, 4, 2)


@pytest.mark.simulator
def test_subnormal_divisor():
    matrix = np.eye(4, dtype=np.float32)[None] * 2.**-140
    result = run(np.zeros((1, 3), np.float32), matrix, np.array([[[0, 1], [0, 0]]]), 0, np.ones(1, bool))
    assert_array_equal(result.visibility, .25)


@pytest.mark.simulator
def test_random_projection():
    rng = np.random.default_rng(124)
    args = scene(129)
    args['pnt'] = rng.uniform(-1, 1, args['pnt'].shape).astype(np.float32)
    args['light_matrix'] += rng.uniform(-.2, .2, args['light_matrix'].shape).astype(np.float32)
    args['depth'] = rng.random((129, 2, 5, 9), dtype=np.float32)
    run(**args)


def compare(args, batches):
    from neuron_sim.render.lighting.shadow_filter import kernel

    expected = reference(**args)
    nenv = args['valid'].shape[0]
    assert len(batches) == (nenv + 127) // 128
    fields = []
    for index, (parts, target) in enumerate(zip(zip(*batches, strict=True), expected, strict=True)):
        for part in parts:
            assert part.dtype == (np.float32 if index == 0 else np.int32)
            assert part.shape == (128, 1, 8, (2, 2, 16, 8)[index])
        fields.append(np.concatenate(parts)[:nenv].reshape(target.shape))
    return check(kernel.ShadowFilter(*fields), expected)


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.lighting.shadow_filter import kernel

    folder = tmp_path_factory.mktemp('shadow_filter')
    compiler = compiled_support.namespace()
    initial = scene(7)
    spec, data = kernel.bind(**initial)
    program = kernel.build(spec)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](program.function, *next(program.batches(data)),
                                               artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA']
    assert compiler['instruction_counts'](folder)['GATHER'] >= spec.lights
    compare(initial, [first])

    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(inputs):
        for name, value in zip(program.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for output in outputs:
            output.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True)
        return tuple(np.load(output) for output in outputs)

    def run(args):
        layout, bound = kernel.bind(**args)
        assert layout == spec
        return compare(args, [replay(batch) for batch in program.batches(bound)])

    return run


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_rebind(compiled, nenv):
    args = scene(nenv)
    first = compiled(args)
    args['depth'] = 1 - args['depth']
    changed = compiled(args)
    assert np.any(first.visibility != changed.visibility)
    assert_array_equal(first.texel_rc, changed.texel_rc)
    args['light_matrix'][:, 0, 0, 3] = .5
    moved = compiled(args)
    assert np.any(moved.texel_rc != changed.texel_rc)
    assert_array_equal(moved.visibility[..., 1], changed.visibility[..., 1])
    args['bias'] = .75
    biased = compiled(args)
    assert np.any(moved.passed != biased.passed)
    assert_array_equal(moved.texel_rc, biased.texel_rc)


@pytest.mark.compiled
@pytest.mark.parametrize('light', [0, 1])
def test_tail(compiled, light):
    args = scene(129)
    before = compiled(args)
    args['depth'][128, light] = 0
    after = compiled(args)
    assert_array_equal(before.visibility[:128], after.visibility[:128])
    assert_array_equal(before.visibility[..., 1-light], after.visibility[..., 1-light])
    assert np.any(before.visibility[128, ..., light] != after.visibility[128, ..., light])


@pytest.mark.compiled
@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf, -.125, 1.125])
def test_invalid(compiled, bad):
    args = scene(7)
    args['depth'][0, 0, 0, 1] = bad
    args['light_matrix'][1, 1, 0, 3] = bad
    args['pnt'][2, 0, 0] = bad
    args['bias'] = np.zeros((7, 2), np.float32)
    args['bias'][3, 0] = bad
    compiled(args)


@pytest.mark.compiled
@pytest.mark.parametrize('divisor', [0., -1., 2.])
def test_divisor(compiled, divisor):
    args = scene(7)
    args['light_matrix'][:, 0, 3, 3] = divisor
    result = compiled(args)
    if divisor <= 0:
        assert_array_equal(result.projected[..., 0], 0)


@pytest.mark.compiled
def test_depth_threshold(compiled):
    args = scene(7)
    args['depth'][:, 0, :, 1] = np.nextafter(np.float32(.5), np.float32(0))
    args['depth'][:, 0, :, 2] = .5
    result = compiled(args)
    assert_array_equal(result.passed[0, 0, 0, 0], [0, 1, 0, 1])


@pytest.mark.compiled
def test_small_positive_w(compiled):
    args = scene(7)
    args['light_matrix'][:, 0] *= 2.**-140
    compiled(args)


@pytest.mark.compiled
def test_compiled_random_projection(compiled):
    args = scene(129)
    rng = np.random.default_rng(124)
    args['pnt'] = rng.uniform(-1, 1, args['pnt'].shape).astype(np.float32)
    args['light_matrix'] += rng.uniform(-.2, .2, args['light_matrix'].shape).astype(np.float32)
    args['depth'] = rng.random(args['depth'].shape, dtype=np.float32)
    compiled(args)
