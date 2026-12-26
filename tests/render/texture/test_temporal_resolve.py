"""Exercise new bindings against one temporal kernel and one allocated trn2 program.

Independent scalar reprojection, neighborhood bounds and history checks.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.texture.temporal_resolve.reference import TemporalFrame, temporal_resolve
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def default_spec():
    from neuron_sim.render.texture.temporal_resolve.kernel import FrameSpec

    return FrameSpec(2, 3, 4, depth_tolerance=.125, history_weight=.7)


def frame(count, seed):
    spec = default_spec()
    rng = np.random.default_rng(seed)
    shape = (count, spec.cameras, spec.height, spec.width)
    return TemporalFrame(rng.uniform(-2, 6, (*shape, 3)).astype(np.float32), np.ones(shape, np.float32),
                         np.full(shape, 2**26, np.int32), np.ones(shape, bool),
                         np.arange(count * 2, dtype=np.int32).reshape(count, 2) + 2**26)


def compiled(kernel, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled_support.namespace()
    first = frame(1, 0)
    args = next(kernel.batches(first, None, np.zeros((*first.depth.shape, 2), np.float32), first.valid))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                simulate_compiled=True)
    assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    assert len(outputs) == 6 and not outputs[-1].any()
    info = resources(folder)
    assert 0 < info['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert info['instructions']['DMA'] == kernel.instructions['DMA']
    assert compiler['instruction_counts'](folder)['GATHER'] > 0
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(6)]

    def replay(*inputs):
        for name, value in zip(kernel.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={(work / "act_info.json").resolve()}'], check=True, cwd=work)
        return tuple(np.load(path) for path in paths)

    return replay


@pytest.fixture(scope='module', params=[pytest.param('level1', marks=pytest.mark.simulator),
                                        pytest.param('level2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.render.texture.temporal_resolve.kernel import build

    spec = default_spec()
    kernel = build(spec)
    if request.param == 'level2':
        launch = compiled(kernel, tmp_path_factory.mktemp('resolve'))
    else:
        def launch(*args):
            from tests.support import kernel_contract_checks as _testing

            with _testing.simulator_only():
                return kernel.simulate_batch(*args)

    def checked_launch(*args):
        results = launch(*args)
        for value, shape, dtype in zip(results, (*kernel.shapes[:5], kernel.shapes[3]),
                                       (*kernel.dtypes[:5], np.int32), strict=True):
            assert value.shape == shape and value.dtype == dtype
        for bits in (results[3], results[5]):
            assert ((bits == 0) | (bits == 1)).all()
        return results

    def check(current, old, motion=None, mask=None, reset=False, reference_old=None):
        if motion is None:
            motion = np.zeros((*current.depth.shape, 2), np.float32)
        if mask is None:
            mask = np.ones_like(current.valid)
        expected = temporal_resolve(current, old if reference_old is None else reference_old, motion, mask, reset,
                                    history_weight=spec.history_weight, depth_tolerance=spec.depth_tolerance)
        saved = [field.copy() for field in old] if old is not None else []
        actual = kernel.resolve(checked_launch, current, old, motion, mask, reset)
        if old is not None:
            for field, snapshot in zip(old, saved, strict=True):
                np.testing.assert_array_equal(field, snapshot, strict=True)
        np.testing.assert_array_equal(actual.history_valid, expected.history_valid, strict=True)
        for got, want in zip(actual.history[1:], expected.history[1:], strict=True):
            np.testing.assert_array_equal(got, want, strict=True)
        got, want = actual.history.rgb, expected.history.rgb
        assert got.dtype == want.dtype and np.isfinite(got).all()
        rejected = ~expected.history_valid
        np.testing.assert_array_equal(got[rejected], want[rejected], strict=True)
        target = want.astype(np.float64)
        ratio = np.max(np.abs(got - target) / (1 + np.abs(target)))
        assert ratio <= 16 * np.finfo(np.float32).eps
        return actual, expected

    return check


def test_clipped_neighborhood(run):
    current, old = frame(1, 1), frame(1, 2)
    current.rgb.fill(2)
    current.rgb[..., 0, 1, :] = 100
    current.valid[..., 0, 1] = False
    current.rgb[..., 1, 1, :] = [4, 6, 8]
    old.rgb[..., 0, 0, :] = [-1, 20, 20]
    result, _ = run(current, old)
    np.testing.assert_allclose(result.history.rgb[0, 0, 0, 0], [2, 4.8, 6.2], rtol=16 * np.finfo(np.float32).eps)


@pytest.mark.parametrize('shift', [(1, -1), (-1, 1), (.625, .25)])
def test_reprojection(run, shift):
    current, old = frame(7, 3), frame(7, 4)
    old.instance_id[..., 1, 1] += 1
    old.depth[..., 1, 2] = 2
    motion = np.full((*current.valid.shape, 2), [shift[0] / 4, shift[1] / 3], np.float32)
    result, _ = run(current, old, motion)
    assert result.history_valid.any() and not result.history_valid.all()


def test_bounds_and_depth(run):
    current, old = frame(7, 5), frame(7, 6)
    motion = np.zeros((*current.valid.shape, 2), np.float32)
    motion[..., 0, :, 0] = [.125, .5, -.375, -.25]
    old.depth[..., 1, :] = [.75, .875, 1.125, 1.25]
    old.valid[..., 2, 2] = False
    mask = np.ones_like(current.valid)
    mask[..., 2, 3] = False
    result, _ = run(current, old, motion, mask)
    np.testing.assert_array_equal(result.history_valid[0, 0], [[1, 0, 0, 0], [0, 1, 1, 0], [1, 1, 0, 0]])


def test_nonfinite(run):
    current, old = frame(7, 7), frame(7, 8)
    motion = np.zeros((*current.depth.shape, 2), np.float32)
    motion[0, 0, 0, :, 1] = [np.nan, -np.inf, np.inf, np.finfo(np.float32).max]
    old.rgb[0, 0, 1, 0, 1] = np.nan
    old.depth[0, 0, 1, 1:] = [np.inf, 0, np.nan]
    current.rgb[0, 0, 2, 0, 0] = np.inf
    current.depth[0, 0, 2, 1:3] = [-1, np.nan]
    current.instance_id[0, 0, 2, 3] = -1
    result, _ = run(current, old, motion)
    assert not result.history_valid[0, 0].any() and result.history_valid[1:].all()


def test_three_commits(run):
    count = 129
    old = reference = None
    for step in range(3):
        current = frame(count, 14 + step)
        motion = np.zeros((*current.valid.shape, 2), np.float32)
        motion[..., 0] = (0, .25, -.25)[step]
        current.valid[step::17] = False
        current.instance_id[..., step] += 1
        current.camera_id[step::5, 1] += 1
        current.depth[::3, :, 1, 2] += step
        mask = np.ones_like(current.valid)
        mask[step::7, 0, 0] = False
        reset = np.arange(count) % 11 == step
        actual, expected = run(current, old, motion, mask, reset, reference)
        assert actual.history_valid.any() == (step > 0)
        assert not actual.history_valid[reset].any()
        if step:
            assert actual.history_valid[-1].any()
        old, reference = actual.history, expected.history
        for field in current:
            field.fill(0)


def test_tail_isolation(run):
    current, old = frame(129, 18), frame(129, 19)
    before, _ = run(current, old)
    old.rgb[-1, 1] += 10
    old.camera_id[-1, 0] += 1
    after, _ = run(current, old)
    np.testing.assert_array_equal(before.history.rgb[:-1], after.history.rgb[:-1])
    assert not after.history_valid[-1, 0].any()
    assert np.any(before.history.rgb[-1, 1] != after.history.rgb[-1, 1])


def test_mixed_motion(run):
    current, old = frame(129, 21), frame(129, 22)
    shape = current.depth.shape
    rng = np.random.default_rng(148)
    for image in (current, old):
        image.valid[:] = rng.random(shape) > .1
        image.depth[:] = rng.choice([1, 1.005, 2], shape)
        image.instance_id[:] += rng.integers(0, 2, shape, dtype=np.int32)
    old.camera_id[::5, 1] += 1
    motion = rng.uniform(-.4, .4, (*shape, 2)).astype(np.float32)
    actual, _ = run(current, old, motion, rng.random(shape) > .1, np.arange(129) % 11 == 0)
    assert actual.history_valid[-1].any()


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_frame(dtype, shape=(1, 1, 3, 4)):
    rgb = np.broadcast_to(np.arange(shape[-1], dtype=dtype)[:, None], (*shape, 3)).copy()
    return TemporalFrame(rgb, np.ones(shape, dtype), np.zeros(shape, np.int32),
                         np.ones(shape, bool), np.arange(math.prod(shape[:2])).reshape(shape[:2]))


def usable(image, pixel):
    return (image.valid[pixel] and image.instance_id[pixel] >= 0 and 0 < image.depth[pixel] < math.inf
            and all(map(math.isfinite, image.rgb[pixel])))


def check(current, previous, motion=None, mask=None, reset=False, weight=0.9, tolerance=0.01):
    shape = current.valid.shape
    dtype = current.rgb.dtype
    if motion is None:
        motion = np.zeros((*shape, 2), dtype)
    if mask is None:
        mask = np.ones(shape, bool)
    with np.errstate(all='raise'):
        result = temporal_resolve(current, previous, motion, mask, reset,
                                  history_weight=weight, depth_tolerance=tolerance)
    height, width = shape[-2:]
    valid = np.zeros(shape, bool)
    used = np.zeros(shape, bool)
    expected = np.zeros(current.rgb.shape, np.float64)
    for pixel in np.ndindex(shape):
        env, camera, row, col = pixel
        if not usable(current, pixel):
            continue
        valid[pixel] = True
        expected[pixel] = current.rgb[pixel]
        if previous is None or np.broadcast_to(reset, shape[:1])[env] or not mask[pixel]:
            continue
        if current.camera_id[env, camera] != previous.camera_id[env, camera]:
            continue
        dx, dy = map(float, motion[pixel])
        horizontal = (col + 0.5) / width - dx
        vertical = (row + 0.5) / height - dy
        if not (0 <= horizontal < 1 and 0 <= vertical < 1):
            continue
        source = (env, camera, int(vertical * height), int(horizontal * width))
        if not usable(previous, source) or previous.instance_id[source] != current.instance_id[pixel]:
            continue
        if abs(float(previous.depth[source]) - float(current.depth[pixel])) > tolerance:
            continue
        used[pixel] = True
        neighbors = []
        for other_row in range(max(0, row - 1), min(height, row + 2)):
            for other_col in range(max(0, col - 1), min(width, col + 2)):
                other = (env, camera, other_row, other_col)
                if usable(current, other):
                    neighbors.append(current.rgb[other])
        for channel, values in enumerate(zip(*neighbors, strict=True)):
            old = float(previous.rgb[source][channel])
            bounded = max(float(min(values)), min(float(max(values)), old))
            expected[pixel][channel] += weight * (bounded - expected[pixel][channel])

    history = result.history
    np.testing.assert_array_equal(result.history_valid, used, strict=True)
    np.testing.assert_array_equal(history.valid, valid, strict=True)
    np.testing.assert_array_equal(history.camera_id, current.camera_id, strict=True)
    np.testing.assert_array_equal(history.depth, np.where(valid, current.depth, -1), strict=True)
    np.testing.assert_array_equal(history.instance_id, np.where(valid, current.instance_id, -1), strict=True)
    assert history.rgb.dtype == dtype and history.rgb.shape == expected.shape
    np.testing.assert_array_equal(history.rgb[~used], expected[~used])
    error = np.max(np.abs(history.rgb - expected) / (1 + np.abs(expected)))
    assert error <= 16 * np.finfo(dtype).eps
    return result


@pytest.mark.parametrize('weight', [0, 0.25, 1])
def test_stationary_clamp(dtype, weight):
    current, old = reference_frame(dtype), reference_frame(dtype)
    old.rgb[0, 0, 1, 1] = [-3, 1.5, 9]
    result = check(current, old, weight=weight)
    assert result.history_valid.all()
    np.testing.assert_array_equal(result.history.rgb[0, 0, 1, 1], [1 - weight, 1 + 0.5 * weight, 1 + weight])


def test_edge_neighborhood(dtype):
    current, old = reference_frame(dtype), reference_frame(dtype)
    current.rgb[:] += 2
    current.valid[0, 0, 0, 1] = False
    current.rgb[0, 0, 0, 1] = 100
    current.rgb[0, 0, 1, 1] = [4, 6, 8]
    old.rgb[0, 0, 0, 0] = [0, 20, 20]
    result = check(current, old, weight=1)
    np.testing.assert_array_equal(result.history.rgb[0, 0, 0, 0], [2, 6, 8])


@pytest.mark.parametrize('shift', [(1, -1), (-1, 1), (0.625, 0.25)])
def test_translation(dtype, shift):
    current, old = reference_frame(dtype), reference_frame(dtype)
    motion = np.full((*current.valid.shape, 2), [shift[0] / 4, shift[1] / 3], dtype)
    old.rgb[:] += np.arange(3, dtype=dtype)[:, None, None] / 8
    old.instance_id[0, 0, 1, 1] = 8
    old.depth[0, 0, 1, 2] = 3
    result = check(current, old, motion)
    assert result.history_valid.any() and not result.history_valid.all()


def test_half_open_screen(dtype):
    current, old = reference_frame(dtype), reference_frame(dtype)
    motion = np.zeros((*current.valid.shape, 2), dtype)
    motion[..., 0] = [0.125, 0.5, -0.375, -0.25]
    result = check(current, old, motion)
    np.testing.assert_array_equal(result.history_valid[0, 0, 0], [True, False, False, False])


def test_visibility_changes(dtype):
    current, old = reference_frame(dtype), reference_frame(dtype)
    current.valid[0, 0, 0, 0] = False
    old.valid[0, 0, 0, 1] = False
    current.instance_id[0, 0, 0, 2] = 4
    old.depth[0, 0, 1] = [0.75, 0.875, 1.125, 1.25]
    mask = np.ones_like(current.valid)
    mask[0, 0, 0, 3] = False
    result = check(current, old, mask=mask, tolerance=0.125)
    assert not result.history_valid[0, 0, 0].any()
    np.testing.assert_array_equal(result.history_valid[0, 0, 1], [False, True, True, False])
    np.testing.assert_array_equal(result.history.valid[0, 0, 0], [False, True, True, True])


def test_bad_samples(dtype):
    current, old = reference_frame(dtype), reference_frame(dtype)
    motion = np.zeros((*current.valid.shape, 2), dtype)
    motion[..., 0, :, 1] = [np.nan, np.inf, -np.inf, np.finfo(dtype).max]
    old.rgb[0, 0, 1, 0, 1] = np.nan
    old.depth[0, 0, 1, 1:] = [np.inf, 0, np.nan]
    current.rgb[0, 0, 2, 0, 0] = np.inf
    current.depth[0, 0, 2, 1:3] = [-1, np.nan]
    current.instance_id[0, 0, 2, 3] = -1
    assert not check(current, old, motion).history_valid.any()


def test_three_frames(dtype):
    first, second, third = reference_frame(dtype), reference_frame(dtype), reference_frame(dtype)
    first.rgb[0, 0, 1, 1] = 2
    second.instance_id[..., 0] = third.instance_id[..., 0] = 7
    second.depth[..., 2] = third.depth[..., 2] = 5
    second.valid[..., 3] = False
    start = check(first, None).history
    middle = check(second, start, weight=0.5)
    np.testing.assert_array_equal(middle.history_valid[0, 0, 1], [False, True, False, False])
    for field in second:
        field.fill(0)
    end = check(third, middle.history, weight=0.5)
    np.testing.assert_array_equal(end.history_valid[0, 0, 1], [True, True, True, False])
    np.testing.assert_array_equal(end.history.rgb[0, 0, 1, 1], [1.25] * 3)


def test_camera_switch_and_reset(dtype):
    current, old = (reference_frame(dtype, (2, 2, 1, 3)) for _ in range(2))
    current.camera_id[1, 0] = 9
    old.rgb[:] += 0.5
    result = check(current, old, reset=[True, False])
    np.testing.assert_array_equal(result.history_valid[:, :, 0, 1], [[False, False], [False, True]])
    assert check(current, result.history).history_valid.all()
    assert not check(current, old, reset=True).history_valid.any()


@pytest.mark.parametrize('count', [7, 129])
def test_mixed_batch(dtype, count):
    rng = np.random.default_rng(48)
    shape = (count, 2, 3, 5)
    current, old = reference_frame(dtype, shape), reference_frame(dtype, shape)
    for image in (current, old):
        image.rgb[:] = rng.uniform(0, 6, image.rgb.shape)
        image.depth[:] = rng.choice([1, 1.005, 2], shape)
        image.instance_id[:] = rng.integers(0, 2, shape)
        image.valid[:] = rng.random(shape) > 0.1
    old.camera_id[::5, 1] += 1
    motion = rng.integers(-1, 2, (*shape, 2)).astype(dtype) / np.array([5, 3], dtype)
    result = check(current, old, motion, rng.random(shape) > 0.1, np.arange(count) % 11 == 0)
    assert result.history_valid[-1].any()
