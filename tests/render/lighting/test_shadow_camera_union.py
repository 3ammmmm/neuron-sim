"""Independent light-space corner enumeration and exact atlas boundary cases.

Replay changing camera inputs against the reference on both physical layouts.
"""

import subprocess
from importlib.util import find_spec
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.lighting.cascade_shadow.reference import cascade_projection
from neuron_sim.render.lighting.shadow_camera_union.reference import run as reference_run
from neuron_sim.runtime import launcher
from neuron_sim.render.lighting.shadow_camera_union import reference as numpy_ref
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

LIGHT = (0, 0, -1)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _box(dtype):
    return np.array(list(product((-2, 2), (-1, 1), (-5, -1))), dtype)[None, None, None]


def _reference(points, direction, shape):
    forward = direction.astype(float) / np.linalg.norm(direction.astype(float))
    vertical = np.eye(3)[1 if abs(forward[1]) < 0.99 else 2]
    vertical -= vertical.dot(forward) * forward
    vertical /= np.linalg.norm(vertical)
    axes = [np.cross(forward, vertical), vertical, forward]
    intervals = []
    aligned = []
    for index, axis in enumerate(axes):
        values = [axis.dot(point) for point in points]
        left, right = min(values), max(values)
        intervals.append((left, right))
        if index < 2:
            count = int(shape[1 - index])
            step = (right - left) / (count - 1)
            target = (left + right) / 2
            cell = int(target // step)
            nearest = min((cell + 1, cell), key=lambda grid: abs(grid * step - target))
            left, right = ((nearest + sign * count / 2) * step for sign in (-1, 1))
        aligned.append((left, right))
    box = np.array(aligned).T
    world = np.eye(4)
    world[:3, :3] = np.array(axes).T @ np.diag((box[1] - box[0]) / 2)
    world[:3, 3] = np.array(axes).T @ box.mean(axis=0)
    return np.array(intervals).T, box, np.linalg.inv(world)


@pytest.mark.parametrize('envs', [1, 7, 129])
def test_corner_enumeration(dtype, envs):
    positions = np.broadcast_to(np.array([[-3, 1, 2], [5, -2, 0], [0, 4, 1]], dtype), (envs, 3, 3)).copy()
    positions[:, :, 0] += np.arange(envs)[:, None] / 32
    rotations = np.broadcast_to(np.eye(3, dtype=dtype), (envs, 3, 3, 3)).copy()
    rotations[:, 1] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
    lights = np.resize(np.array([[2, -3, -4], [0, 1, 0], [-1, 20, 2], LIGHT], dtype), (envs, 3))
    corners = cascade_projection(positions, rotations, [54, 63, 78], [1, 1.5, 0.75], lights, [1, 3, 8]).corners
    shapes = np.broadcast_to([[32, 64], [127, 91]], (envs, 2, 2)).copy()
    shapes[1::2] *= 2
    valid = np.ones((envs, 3, 2), bool)
    valid[::2, 2, 0] = False
    valid[1::3, 0, 1] = False
    result = reference_run(corners, lights, shapes, valid)
    np.testing.assert_array_equal(result.covered, valid, strict=True)
    assert result.active.all() and result.active.dtype == bool
    expected = [np.empty(field.shape) for field in result[:3]]
    for env, level in np.ndindex(envs, 2):
        points = corners[env, valid[env, :, level], level].reshape(-1, 3).astype(float)
        reference = _reference(points, lights[env], shapes[env, level])
        for field, value in zip(expected, reference, strict=True):
            field[env, level] = value
        homogeneous = np.column_stack((points, np.ones(len(points))))
        transform = result.light_matrix[env, level].astype(float)
        projected = homogeneous @ transform.T
        assert np.all(np.abs(projected) <= 1 + 16 * np.finfo(dtype).eps)
        np.testing.assert_array_equal(projected[:, 3], 1)
    for actual, target in zip(result[:3], expected, strict=True):
        assert actual.dtype == dtype and actual.shape == target.shape
        ratio = np.abs(actual.astype(float) - target) / ((1 + np.abs(target)) * 16 * np.finfo(dtype).eps)
        assert ratio.max() <= 1


def test_disjoint_second_camera_and_frame_changes(dtype):
    corners = np.repeat(_box(dtype), 2, axis=1)
    for offset, left, right in [(12, -2, 14), (-12, -14, 2), (0, -2, 2)]:
        corners[:, 1] = corners[:, 0] + np.array([offset, 0, 0], dtype)
        result = reference_run(corners, LIGHT, (3, 5))
        np.testing.assert_array_equal(result.bounds[0, 0], [[left, -1, 1], [right, 1, 5]])
        assert result.covered.all()
        width = (right - left) / 4
        center = np.floor((left + right) / (2 * width) + 0.5) * width
        expected = np.diag([2 / (5 * width), 2 / 3, -0.5, 1]).astype(dtype)
        expected[:3, 3] = [-2 * center / (5 * width), 0, -1.5]
        np.testing.assert_array_equal(result.light_matrix[0, 0], expected)


def test_reorder_invalid_and_disabled(dtype):
    corners = np.tile(_box(dtype), (2, 5, 2, 1, 1))
    corners[:, 1] += 10
    corners[:, 2, 0, 3, 1] = np.nan
    corners[:, 2, 1, 4, 2] = np.inf
    corners[:, 3] = 7
    corners[:, 4] -= 100
    valid = np.array([[True, False, True, True, False], [True, True, True, True, False]])
    order = [4, 2, 1, 0, 3]
    result = reference_run(corners, LIGHT, (8, 16), valid)
    shuffled = reference_run(corners[:, order], LIGHT, (8, 16), valid[:, order])
    expected = valid.copy()
    expected[:, 2:4] = False
    np.testing.assert_array_equal(result.covered, np.repeat(expected[..., None], 2, axis=2))
    np.testing.assert_array_equal(shuffled.covered, result.covered[:, order])
    for field in ('bounds', 'aligned_bounds', 'light_matrix', 'active'):
        np.testing.assert_array_equal(getattr(result, field), getattr(shuffled, field))
    np.testing.assert_array_equal(result.bounds[:, 0], [[[-2, -1, 1], [2, 1, 5]], [[-2, -1, -9], [12, 11, 5]]])


@pytest.mark.parametrize('cameras', [0, 3])
def test_all_off(dtype, cameras):
    corners = np.tile(_box(dtype), (7, cameras, 2, 1, 1))
    result = reference_run(corners, LIGHT, (32, 64), False)
    assert result.covered.shape == (7, cameras, 2) and result.active.shape == (7, 2)
    for field in result:
        np.testing.assert_array_equal(field, 0)


def test_clip_before_union(dtype):
    corners = np.tile(_box(dtype), (1, 2, 3, 1, 1))
    corners[:, 1, :, :, 0] += 10
    limits = [[[3, -2, 0], [7, 2, 6]], [[1, 0, 2], [4, 1, 4]], [[-1, -2, 0], [9, 2, 3]]]
    result = reference_run(corners, LIGHT, (5, 9), clip_bounds=limits)
    np.testing.assert_array_equal(result.covered, [[[False, True, True], [False, False, True]]])
    np.testing.assert_array_equal(result.active, [[False, True, True]])
    np.testing.assert_array_equal(result.bounds[0, 1:], [[[1, 0, 2], [2, 1, 4]], [[-1, -1, 1], [9, 1, 3]]])
    for field in result[:3]:
        np.testing.assert_array_equal(field[0, 0], 0)


def test_clip_threshold(dtype):
    corners = np.tile(_box(dtype), (129, 1, 1, 1, 1))
    offsets = np.arange(-64, 65, dtype=dtype) / 1024
    corners[:, 0, 0, :, 0] += offsets[:, None]
    result = reference_run(corners, LIGHT, (8, 16), clip_bounds=[[2, -1, 1], [4, 1, 5]])
    near = np.count_nonzero(abs(offsets) < 16 * np.finfo(dtype).eps)
    assert near <= 0.01 * offsets.size
    np.testing.assert_array_equal(result.covered[:, 0, 0], offsets > 0)
    np.testing.assert_array_equal(result.active[:, 0], offsets > 0)


def test_subtexel_motion(dtype):
    corners = np.tile(_box(dtype), (129, 1, 1, 1, 1))
    shifts = np.arange(-64, 65, dtype=dtype) / 128 + 0.5
    corners[:, 0, 0, :, 0] += shifts[:, None]
    corners[:, 0, 0, :, 1] -= shifts[:, None] / 2
    result = reference_run(corners, LIGHT, (5, 5))
    near = np.count_nonzero(abs(shifts - 0.5) < 16 * np.finfo(dtype).eps * 1.5)
    assert near <= 0.01 * shifts.size
    centers = result.aligned_bounds[:, 0].mean(axis=1)
    np.testing.assert_array_equal(centers[:, 0], shifts >= 0.5)
    np.testing.assert_array_equal(centers[:, 1], -0.5 * (shifts > 0.5))
    np.testing.assert_array_equal(result.light_matrix[:, 0, 0, 3], dtype(-0.4) * (shifts >= 0.5))
    np.testing.assert_array_equal(result.light_matrix[:, 0, 1, 3], dtype(0.4) * (shifts > 0.5))


@pytest.mark.parametrize('light,shape', [((0, 0, 0), (8, 8)), ((0, np.nan, 1), (8, 8)), (LIGHT, (8, 1))])
def test_invalid_configuration(light, shape):
    with pytest.raises(ValueError):
        reference_run(_box(np.float32), light, shape)


def boxes(envs=1):
    corners = np.array(list(product((-2, 2), (-1, 1), (-5, -1))), np.float32)
    points = np.tile(corners, (envs, 3, 2, 1, 1))
    points[:, 1, :, :, 0] += 12
    points[:, 2, :, :, 1] -= 8
    return dict(corners=points, light_xdir=(0, 0, -1), resolution=[[3, 5], [8, 16]],
                valid=np.ones((envs, 3, 2), bool))


def compare(args, result):
    from neuron_sim.render.lighting.shadow_camera_union import kernel

    reference = numpy_ref.run(**args)
    errors = {}
    for name, actual, expected in zip(kernel.BINDING.writes, result, reference, strict=True):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        if expected.dtype == bool:
            assert_array_equal(actual, expected, err_msg=name)
            continue
        assert actual.dtype == np.float32
        assert_array_equal(actual[~reference.active].view(np.uint32), 0)
        delta = np.abs(actual.astype(float) - expected)
        ratio = delta / ((1 + np.abs(expected.astype(float))) * 16 * np.finfo(np.float32).eps)
        errors[name] = float(delta.max()), float(ratio.max())
        assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape), errors)
    assert_array_equal(result.light_matrix[..., 3, :], reference.light_matrix[..., 3, :])
    return result


def simulate(args):
    from neuron_sim.render.lighting.shadow_camera_union import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data = kernel.bind(**args)
    with _testing.simulator_only():
        result = launcher.run_segment(model, data, kernel.BINDING.segment, device='sim')
    assert launcher.last_run()['execution'] == 'simulator'
    return compare(args, kernel.ShadowCameraUnion(*(getattr(result, name) for name in kernel.BINDING.writes)))


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.lighting.shadow_camera_union import kernel

    folder = tmp_path_factory.mktemp('union')
    initial = boxes()
    model, data = kernel.bind(**initial)
    program = kernel.build(model)
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(program.function, *next(program.batches(data)),
                                   artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA']

    def unpack(bound, batches):
        fields = []
        for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True):
            host = getattr(bound, name)
            for part in parts:
                assert part.shape[:2] == (128, 1)
                assert part.dtype == (np.int32 if host.dtype == bool else np.float32)
                if host.dtype == bool:
                    assert ((part == 0) | (part == 1)).all()
            fields.append(np.concatenate(parts)[:bound.nenv].reshape(host.shape).astype(host.dtype, copy=False))
        return kernel.ShadowCameraUnion(*fields)

    compare(initial, unpack(data, [first]))
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(batch):
        for name, value in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for output in outputs:
            output.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True)
        return tuple(np.load(output) for output in outputs)

    def execute(args):
        spec, bound = kernel.bind(**args)
        assert spec.sizes == model.sizes
        batches = [replay(batch) for batch in program.batches(bound)]
        return compare(args, unpack(bound, batches))

    return execute


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request):
    return simulate if request.param == 'nki' else request.getfixturevalue('compiled')


def test_disjoint_last_camera_and_new_frame(run):
    args = boxes()
    for offset in (1000, -1000):
        args['corners'][:, 2] = args['corners'][:, 0] + [offset, 0, 0]
        result = run(args)
        assert_array_equal(result.bounds[0, 0, :, 0], [min(-2, offset - 2), max(14, offset + 2)])


def test_reorder_and_invalid_corners(run):
    args = boxes(7)
    args['corners'][::2, 1, 0, 7, 2] = np.nan
    args['corners'][1::2, 2, 1, 0, 0] = np.inf
    args['corners'][2, 0, 1] = 7
    args['valid'][::3, 0, 0] = False
    original = run(args)
    order = [2, 0, 1]
    for key in ('corners', 'valid'):
        args[key] = args[key][:, order]
    shuffled = run(args)
    assert_array_equal(shuffled.covered, original.covered[:, order])
    for name in ('bounds', 'aligned_bounds', 'light_matrix', 'active'):
        assert_array_equal(getattr(shuffled, name), getattr(original, name))


def test_kernel_all_off(run):
    for field in run(dict(boxes(7), valid=False)):
        assert_array_equal(field, 0)


def test_kernel_clip_before_union(run):
    limits = [[[3, -2, 0], [7, 2, 6]], [[1, 0, 2], [11, 1, 4]]]
    result = run(dict(boxes(), clip_bounds=limits))
    assert_array_equal(result.covered[0], [[False, True], [False, True], [False, False]])
    assert_array_equal(result.bounds[0, 1], [[1, 0, 2], [11, 1, 4]])


def test_invalid_and_touching_limits(run):
    limits = [[[np.nan, -2, 0], [7, 2, 6]], [[2, -2, 0], [10, 2, 6]]]
    result = run(dict(boxes(), clip_bounds=limits))
    assert not result.covered.any()


def test_signed_half_texel(run):
    args = boxes(2)
    args['corners'][:, 0, :, :, 0] += np.array([.5, -1.5], 'f')[:, None, None]
    result = run(dict(args, valid=np.array([[True, False, False]])))
    assert_array_equal(result.aligned_bounds[:, 0, :, 0], [[-1.5, 3.5], [-3.5, 1.5]])


def test_direction_switch_and_masks(run):
    args = boxes(7)
    args['valid'][::2, :, 1] = False
    args['valid'][1::2, 1:, 0] = False
    for light in ([0, 5, 0], [2, -3, -4]):
        run(dict(args, light_xdir=light, resolution=[31, 64]))


def test_cascades_129(run):
    positions = np.broadcast_to(np.array([[-3, 1, 2], [5, -2, 0], [0, 4, 1]], 'f'), (129, 3, 3)).copy()
    positions[:, :, 0] += np.arange(129)[:, None] / 32
    rotations = np.broadcast_to(np.eye(3, dtype='f'), (129, 3, 3, 3)).copy()
    rotations[:, 1] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
    lights = np.resize(np.array([[2, -3, -4], [0, 1, 0], [-1, 20, 2], [0, 0, -1]], 'f'), (129, 3))
    corners = cascade_projection(positions, rotations, [54, 63, 78], [1, 1.5, .75], lights, [1, 3, 8]).corners
    sizes = np.broadcast_to([[32, 64], [127, 91]], (129, 2, 2)).copy()
    sizes[1::2] *= 2
    valid = np.ones((129, 3, 2), bool)
    valid[::2, 2, 0] = False
    valid[1::3, 0, 1] = False
    result = run(dict(corners=corners, light_xdir=lights, resolution=sizes, valid=valid))
    assert_array_equal(result.covered, valid)
    assert not np.array_equal(result.bounds[0], result.bounds[-1])
