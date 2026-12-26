"""Compare fresh frames on both simulators, reusing one physical trn2 program, then scalar replay and analytic footprints for variable-width shadows.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.lighting.soft_shadow.reference import soft_shadow as reference
from neuron_sim.render.lighting.soft_shadow.reference import soft_shadow
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def frame(nenv=1):
    points = np.zeros((nenv, 2, 4, 3), np.float32)
    points[..., 2] = .5
    maps = np.ones((nenv, 2, 7, 9), np.float32)
    maps[..., 3:6] = .375
    return dict(pnt=points, light_matrix=np.tile(np.eye(4, dtype=np.float32), (nenv, 2, 1, 1)),
                depth=maps, bias=np.zeros((nenv, 2), np.float32), valid=np.ones(points.shape[:-1], bool),
                light_size=np.tile(np.array([1., 4.], np.float32), (nenv, 1)), light_valid=np.ones((nenv, 2), bool))


def check(result, expected):
    assert_array_equal(result.blocker_count, expected.blocker_count, strict=True)
    assert_array_equal(result.projected, expected.projected, strict=True)
    for name in ('filter_radius', 'visibility'):
        value = getattr(result, name)
        target = getattr(expected, name).astype(np.float64)
        assert value.shape == target.shape and value.dtype == np.float32
        endpoint = (target == 0) | (target == (1 if name == 'visibility' else 9))
        assert_array_equal(value[endpoint], target[endpoint])
        error = np.abs(value - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(target)))
        assert ratio.max() <= 1
    return result


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.lighting.soft_shadow import kernel

    folder = tmp_path_factory.mktemp('soft_shadow')
    helper = compiled_support.namespace()
    initial = frame()
    spec, data = kernel.bind(**initial)
    program = kernel.build(spec)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = helper['compile_trn2'](program.function, *next(program.batches(data)),
                                            artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert helper['instruction_counts'](folder)['GATHER'] >= 2 * spec.lights
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(4)]

    def replay(inputs):
        for name, value in zip(program.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    def unpack(state, batches):
        fields = []
        for name, chunks in zip(program.writes, zip(*batches, strict=True), strict=True):
            target = getattr(state, name)
            values = np.concatenate(chunks)[:state.nenv].reshape(target.shape)
            if name == 'projected':
                assert np.isin(values, (0, 1)).all()
                values = values.astype(bool)
            fields.append(values)
        return kernel.SoftShadow(*fields)

    check(unpack(data, [first]), reference(**initial))

    def run(**args):
        current, state = kernel.bind(**args)
        assert current == spec
        return unpack(state, [replay(batch) for batch in program.batches(state)])

    return run


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request):
    from neuron_sim.render.lighting.soft_shadow import kernel

    execute = kernel.soft_shadow if request.param == 'nki' else request.getfixturevalue('compiled')

    def compare(args):
        expected = reference(**args)
        return check(execute(**args), expected)

    return compare


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_heterogeneous(run, nenv):
    args = frame(nenv)
    rng = np.random.default_rng(144 + nenv)
    args['pnt'][:] = rng.uniform(-1, 1, args['pnt'].shape)
    args['light_matrix'] += rng.uniform(-.15, .15, args['light_matrix'].shape).astype(np.float32)
    args['depth'][:] = rng.random(args['depth'].shape, dtype=np.float32)
    args['light_size'][:] = rng.uniform(0, 3, (nenv, 2))
    args['bias'][:] = rng.uniform(-.08, .08, (nenv, 2))
    args['valid'][::3, 0, 2] = False
    args['light_valid'][1::4, 1] = False
    result = run(args)
    assert np.any((result.visibility > 0) & (result.visibility < 1))


@pytest.mark.parametrize('stored,count,radius,visibility', [(.875, 0, 0, 1), (.75, 0, 0, 1), (.375, 9, 1, 0),
                                                           (0., 9, 9, 0), (.03125, 9, 9, 0)])
def test_plane(run, stored, count, radius, visibility):
    args = frame()
    args['depth'] = np.full((2, 7, 9), stored, np.float32)
    args['light_matrix'] = args['light_matrix'][0]
    args['light_size'] = 1.
    result = run(args)
    assert_array_equal(result.blocker_count, count)
    assert_array_equal(result.filter_radius, radius)
    assert_array_equal(result.visibility, visibility)


def test_mixed_blocker_mean_and_tap_weights(run):
    args = frame()
    args['depth'][:] = 1
    args['depth'][..., 3, 4:6] = [.25, .5]
    args['light_size'] = 1.
    result = run(args)
    assert_array_equal(result.blocker_count, 2)
    assert_array_equal(result.filter_radius, 1)
    assert_array_equal(np.rint(25 * result.visibility), 17)


def test_empty_search_and_zero_size(run):
    args = frame()
    args['depth'][:, 0] = np.nan
    args['depth'][:, 1] = 0
    args['light_size'] = [1., 0.]
    args['valid'][0, 1] = False
    result = run(args)
    assert_array_equal(result.projected[0, 0], True)
    assert_array_equal(result.blocker_count[0, 0], [[0, 9]] * 4)
    assert_array_equal(result.filter_radius, 0)
    assert_array_equal(result.visibility[0, 0], [[1, 0]] * 4)
    assert_array_equal(result.visibility[0, 1], 0)


def test_change_frame(run):
    args = frame(7)
    first = run(args)
    assert_array_equal(first.filter_radius[0, 0, 0], [1, 4])
    assert_array_equal(np.rint(25 * first.visibility[0, 0, 0]), [0, 20])
    args['light_size'][:] = [2, 0]
    second = run(args)
    assert_array_equal(np.rint(25 * second.visibility[0, 0, 0]), [10, 0])
    args['depth'][:] = 1
    assert_array_equal(run(args).visibility, 1)


def test_corners(run):
    args = frame()
    args['pnt'].reshape(-1, 3)[:] = [[-1, 1, .5], [1, -1, .5], [1, 1, .5], [-1, -1, .5],
                                     [1.01, 0, 0], [0, -1.01, 0], [0, 0, -1.01], [0, 0, 1.01]]
    args['depth'][:] = 1
    args['depth'][..., 0, 0] = .375
    args['depth'][..., -1, -1] = .375
    result = run(args)
    assert_array_equal(result.blocker_count[0, 0, :, 0], [4, 9, 0, 0])
    assert not result.projected[0, 1].any()


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf, -.25, 1.25])
def test_invalid(run, bad):
    args = frame(7)
    args['depth'][0, :, 2:4, 3:5] = bad
    args['pnt'][1, 0, 0, 1] = bad
    args['light_matrix'][2, 1, 0, 0] = bad
    args['light_size'][3, 0] = bad
    args['bias'][4, 1] = bad
    args['light_matrix'][5, :, 3, 3] = 0
    args['light_matrix'][6, :, 3, 3] = -1
    result = run(args)
    assert_array_equal(result.blocker_count[0], 5)
    assert not result.projected[5:].any()


def test_bias_and_zero_gap(run):
    args = frame()
    args['depth'][..., 3:6] = .8125
    args['bias'] = [-.125, -.0625]
    result = run(args)
    assert_array_equal(result.filter_radius, 0)
    assert_array_equal(result.blocker_count[0, 0, 0], [9, 0])
    assert_array_equal(result.visibility[0, 0, 0], [0, 1])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def replay(point, matrix, plane, bias, enabled, size):
    scalar = point.dtype.type
    clip = matrix @ np.append(point, scalar(1))
    if not enabled or clip[3] <= 0 or any(abs(coord) > clip[3] for coord in clip[:3]):
        return 0, 0, 0, False
    horizontal, vertical, depth = clip[:3] / clip[3]
    height, width = plane.shape
    center_row = height * (1 - vertical) / 2
    center_col = width * (1 + horizontal) / 2
    receiver = (depth + 1) / 2

    def read(delta_row, delta_col):
        row = min(height - 1, max(0, math.floor(center_row + delta_row)))
        col = min(width - 1, max(0, math.floor(center_col + delta_col)))
        return plane[row, col]

    blockers = []
    for index in range(9):
        row, col = divmod(index, 3)
        value = read(row - 1, col - 1)
        if 0 <= value <= 1 and value < receiver - bias:
            blockers.append(value)
    if not blockers:
        return 0, 0, 1, True
    average = sum(blockers, scalar(0)) / len(blockers)
    radius = scalar(0)
    if size and receiver > average:
        radius = scalar(max(plane.shape))
        if average:
            radius = min(radius, size * (receiver - average) / average)
    hits = 0
    for index in range(25):
        row, col = divmod(index, 5)
        value = read((row - 2) * radius / 2, (col - 2) * radius / 2)
        if 0 <= value <= 1 and value >= receiver - bias:
            hits += 1
    return len(blockers), radius, scalar(hits / 25), True


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_scalar_replay(dtype, nenv):
    env = np.arange(nenv)
    points = np.tile(np.array([[[-0.75, 0.25, 0.5], [0.125, -0.25, 0.25]],
                               [[0.5, 0.75, 0], [0.75, -0.75, 0.5]]], dtype), (nenv, 1, 1, 1))
    valid = np.ones(points.shape[:-1], bool)
    valid[::3, 1, 0] = False
    matrices = np.tile(np.eye(4, dtype=dtype), (nenv, 3, 1, 1))
    matrices[:, 0, 0, 3] = (env % 5) / 8
    matrices[:, 1, 1, 1] = -1
    matrices[:, 2, 3, 2] = -0.5
    batch, lamp, row, col = np.indices((nenv, 3, 7, 11))
    plane = ((3 + row + col + lamp + batch % 4) / 32).astype(dtype)
    plane[col + 2 * row > 9 + batch % 7] = 1
    active = np.ones((nenv, 3), bool)
    active[1::4, 1] = False
    size = np.array([0.75, 1.25, 2.25], dtype)
    bias = ((env % 3 + 1) / 128).astype(dtype)[:, None]
    result = soft_shadow(points, matrices, plane, bias, valid, size, light_valid=active)
    expected = [np.empty((*valid.shape, 3), kind) for kind in (np.int32, dtype, dtype, bool)]
    for batch_id, camera, pixel, light in np.ndindex(expected[0].shape):
        index = (batch_id, camera, pixel)
        values = replay(points[index], matrices[batch_id, light], plane[batch_id, light], bias[batch_id, 0],
                        valid[index] and active[batch_id, light], size[light])
        for field, value in zip(expected, values, strict=True):
            field[(*index, light)] = value
    for actual, ref in zip(result, expected, strict=True):
        assert_array_equal(actual, ref, strict=True)
    assert np.any((result.visibility > 0) & (result.visibility < 1))


def query(dtype, maps, size, points=((0, 0, 0.5),), bias=0):
    matrix = np.tile(np.eye(4, dtype=dtype), (len(maps), 1, 1))
    return soft_shadow(np.array([points], dtype), matrix, np.asarray(maps, dtype), bias,
                       np.ones((1, len(points)), bool), size)


@pytest.mark.parametrize(('stored', 'count', 'radius', 'visible'), [
    (1, 0, 0, 1), (0.75, 0, 0, 1), (0.5, 9, 0.5, 0), (0.25, 9, 2, 0), (0, 9, 7, 0),
])
def test_constant_plane(dtype, stored, count, radius, visible):
    result = query(dtype, np.full((1, 4, 7), stored), 1)
    assert_array_equal(result.projected, True)
    assert_array_equal(result.blocker_count, count)
    assert_array_equal(result.filter_radius, radius)
    assert_array_equal(result.visibility, visible)


def test_variable_footprint(dtype):
    maps = np.ones((4, 7, 11), dtype)
    maps[:, :, 4:7] = 0.25
    result = query(dtype, maps, [0, 0.5, 1, 2])
    assert_array_equal(result.visibility[0, 0], np.array([0, 0, 2/5, 4/5], dtype))
    assert_array_equal(result.filter_radius[0, 0], [0, 1, 2, 4])
    assert_array_equal(result.blocker_count, 9)


def test_receiver_distance(dtype):
    maps = np.ones((1, 5, 9), dtype)
    maps[:, :, 3:6] = 0.25
    result = query(dtype, maps, 1, [(0, 0, 0), (0, 0, 0.5)])
    assert_array_equal(result.filter_radius.ravel(), [1, 2])
    assert_array_equal(result.visibility.ravel(), np.array([0, 2/5], dtype))


def test_corner_and_outside(dtype):
    maps = np.ones((1, 4, 6), dtype)
    maps[0, 0, 0] = 0.25
    points = [(-1, 1, 0.5), (1, -1, 1), (-1.01, 0, 0), (0, 1.01, 0), (0, 0, -1.01), (0, 0, 1.01)]
    result = query(dtype, maps, 1, points)
    assert_array_equal(result.projected.ravel(), [True, True, False, False, False, False])
    assert_array_equal(result.blocker_count.ravel(), [4, 0, 0, 0, 0, 0])
    assert_array_equal(result.filter_radius.ravel(), [2, 0, 0, 0, 0, 0])
    assert_array_equal(result.visibility.ravel(), np.array([16/25, 1, 0, 0, 0, 0], dtype))


def test_bias_and_invalid_taps(dtype):
    maps = [[[np.nan, -1, np.inf], [0.125, 0.375, 0.625], [2, 1, 1]]]
    result = query(dtype, maps, 0.5, bias=0.125)
    assert_array_equal(result.blocker_count, 2)
    assert_array_equal(result.filter_radius, 1)
    assert_array_equal(result.visibility, dtype(12/25))


def test_invalid_projection(dtype):
    matrices = np.tile(np.eye(4, dtype=dtype), (6, 1, 1))
    matrices[:2, 3, 3] = [0, -1]
    matrices[2, 0, 0] = np.nan
    with np.errstate(all='raise'):
        result = soft_shadow(np.zeros((1, 3), dtype), matrices, np.zeros((6, 1, 1), dtype),
                             [0, 0, 0, np.inf, 0, 0], np.ones(1, bool), [1, 1, 1, 1, -1, np.nan])
    for field in result:
        assert_array_equal(field, np.zeros((1, 6), field.dtype))
