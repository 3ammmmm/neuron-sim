"""Denoiser of the path tracer: the edge-avoiding filter's formula and invariants, demodulation, the temporal
running mean, reprojection, input checks, and the kernels against the reference in the NKI simulator.
"""

from math import exp

import numpy as np
import pytest

from neuron_sim.render.pathtrace.pathtrace_denoise import reference
from neuron_sim.render.pathtrace.pathtrace_denoise.static import ATROUS, EPSILON, TEMPORAL, WEIGHTS

SIGMAS = dict(sigma_color=0.6, sigma_normal=0.2, sigma_depth=0.05, sigma_albedo=0.1)


def _scene(shape=(2, 9, 11), seed=0, dtype=np.float64, miss=0.2):
    """Random colour, albedo, unit normals and depth (about ``miss`` of the pixels are misses, depth -1)."""
    rng = np.random.default_rng(seed)
    color = rng.uniform(0.0, 2.0, (*shape, 3))
    albedo = rng.uniform(0.05, 1.0, (*shape, 3))
    normal = rng.normal(size=(*shape, 3))
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    depth = rng.uniform(1.0, 3.0, shape)
    depth[rng.random(shape) < miss] = -1.0
    return tuple(array.astype(dtype) for array in (color, albedo, normal, depth))


def _atrous(color, albedo, normal, depth, iterations=3, demodulate=False, **sigmas):
    return reference.atrous(color, albedo, normal, depth, iterations=iterations, demodulate=demodulate,
                            **{**SIGMAS, **sigmas})


def _direct(color, albedo, normal, depth, step, sigma_color, sigma_normal, sigma_depth, sigma_albedo):
    """The filter pass written pixel by pixel from its definition, for one ``(H, W)`` image."""
    height, width = depth.shape
    out = np.zeros_like(color)
    for y in range(height):
        for x in range(width):
            total, weight = np.zeros(3), 0.0
            hit = depth[y, x] >= 0
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    qy, qx = y + dy * step, x + dx * step
                    if not (0 <= qy < height and 0 <= qx < width) or (depth[qy, qx] >= 0) != hit:
                        continue
                    exponent = np.sum((color[y, x] - color[qy, qx]) ** 2) / sigma_color ** 2
                    if hit:
                        relative = (depth[y, x] - depth[qy, qx]) / max(depth[y, x], EPSILON)
                        exponent += (np.sum((normal[y, x] - normal[qy, qx]) ** 2) / sigma_normal ** 2
                                     + relative ** 2 / sigma_depth ** 2
                                     + np.sum((albedo[y, x] - albedo[qy, qx]) ** 2) / sigma_albedo ** 2)
                    w = WEIGHTS[dy + 2] * WEIGHTS[dx + 2] * exp(-exponent)
                    total += w * color[qy, qx]
                    weight += w
            out[y, x] = total / weight
    return out


def test_static_values():
    assert ATROUS.reads == ('color', 'albedo', 'normal', 'depth') and ATROUS.writes == ('filtered',)
    assert TEMPORAL.reads == ('color', 'history', 'count', 'accept') and TEMPORAL.writes == ('blended', 'counted')
    assert len(WEIGHTS) == 5 and sum(WEIGHTS) == 1.0 and WEIGHTS == WEIGHTS[::-1]
    assert EPSILON == 1e-3


@pytest.mark.parametrize('step', [1, 2])
def test_atrous_step_equals_the_definition(step):
    color, albedo, normal, depth = _scene((1, 5, 7), seed=step, miss=0.3)
    sigmas = dict(sigma_color=0.9, sigma_normal=0.7, sigma_depth=0.3, sigma_albedo=0.5)
    actual = reference.atrous_step(color, albedo, normal, depth, step, **sigmas)
    expected = _direct(color[0], albedo[0], normal[0], depth[0], step, *sigmas.values())
    np.testing.assert_allclose(actual[0], expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_constant_image_unchanged(dtype):
    _, albedo, normal, depth = _scene(seed=1, dtype=dtype)
    color = np.broadcast_to(np.array([0.3, 1.7, 0.9], dtype), albedo.shape).copy()
    actual = _atrous(color, albedo, normal, depth, iterations=4)
    assert actual.dtype == dtype and actual.shape == color.shape
    np.testing.assert_allclose(actual, color, rtol=1e-6 if dtype == np.float32 else 1e-12)


def test_output_inside_input_range():
    color, albedo, normal, depth = _scene((3, 12, 10), seed=2)
    color[0, 4, 4] = 50.0
    for iterations in (1, 3, 5):
        actual = _atrous(color, albedo, normal, depth, iterations=iterations, sigma_color=3.0)
        assert np.all(actual >= color.min(axis=(0, 1, 2)) - 1e-12)
        assert np.all(actual <= color.max(axis=(0, 1, 2)) + 1e-12)


def test_no_bleeding_across_a_normal_edge():
    shape = (1, 12, 16)
    color = np.zeros((*shape, 3))
    color[..., 8:, :] = 1.0
    normal = np.zeros((*shape, 3))
    normal[..., :8, 2] = 1.0
    normal[..., 8:, 0] = 1.0
    albedo = np.full((*shape, 3), 0.5)
    depth = np.ones(shape)
    actual = _atrous(color, albedo, normal, depth, iterations=3)
    assert np.all(actual[..., :8, :] < 1e-12)
    assert np.all(actual[..., 8:, :] > 1.0 - 1e-12)


def test_symmetric_under_image_flips():
    color, albedo, normal, depth = _scene((2, 10, 13), seed=3)
    expected = _atrous(color, albedo, normal, depth, iterations=3, demodulate=True)
    for axes in ((-2,), (-3,), (-3, -2)):
        image_axes = tuple(axis + 1 for axis in axes)
        flipped = _atrous(*(np.flip(array, axes) for array in (color, albedo, normal)), np.flip(depth, image_axes),
                          iterations=3, demodulate=True)
        np.testing.assert_allclose(flipped, np.flip(expected, axes), rtol=1e-12, atol=1e-14)


def test_misses_never_mix_with_hits():
    color, albedo, normal, depth = _scene((2, 14, 14), seed=4, miss=0.5)
    miss = depth < 0
    color[miss] += 10.0
    actual = _atrous(color, albedo, normal, depth, iterations=4, sigma_color=1e3, sigma_normal=1e3,
                     sigma_depth=1e3, sigma_albedo=1e3)
    assert np.all((actual[miss] >= 10.0) & (actual[miss] <= 12.0))
    assert np.all((actual[~miss] >= 0.0) & (actual[~miss] <= 2.0))


def test_misses_use_the_colour_term_only():
    color, albedo, normal, depth = _scene((1, 8, 9), seed=5)
    depth[:] = -1.0
    expected = _atrous(color, np.zeros_like(albedo), np.zeros_like(normal), depth)
    np.testing.assert_allclose(_atrous(color, albedo, normal, depth), expected, rtol=1e-12)
    depth[0, 0, 0] = -7.5
    np.testing.assert_allclose(_atrous(color, albedo, normal, depth), expected, rtol=1e-12)


def test_single_pixel_and_large_steps_keep_the_colour():
    color, albedo, normal, depth = _scene((2, 1, 1), seed=6)
    np.testing.assert_allclose(_atrous(color, albedo, normal, depth, iterations=5), color, rtol=1e-12)
    color, albedo, normal, depth = _scene((2, 4, 5), seed=6)
    actual = reference.atrous_step(color, albedo, normal, depth, 8, **SIGMAS)
    np.testing.assert_allclose(actual, color, rtol=1e-12)


def test_iterations_double_the_step_and_shrink_the_colour_width():
    color, albedo, normal, depth = _scene((2, 9, 12), seed=7)
    guides = dict(sigma_normal=0.2, sigma_depth=0.05, sigma_albedo=0.1)
    expected = color
    for index in range(3):
        expected = reference.atrous_step(expected, albedo, normal, depth, 2 ** index,
                                         sigma_color=0.6 * 2.0 ** (-index / 2.0), **guides)
    np.testing.assert_allclose(_atrous(color, albedo, normal, depth, iterations=3), expected, rtol=1e-12)
    unchanged = _atrous(color, albedo, normal, depth, iterations=0)
    np.testing.assert_array_equal(unchanged, color)
    assert unchanged is not color


def test_demodulation_round_trip_with_constant_albedo():
    color, _, normal, depth = _scene((1, 10, 10), seed=8, miss=0.0)
    tint = np.array([0.5, 0.25, 0.8])
    albedo = np.broadcast_to(tint, color.shape).copy()
    flat = np.broadcast_to(np.array([0.2, 0.4, 0.6]), color.shape).copy()
    np.testing.assert_allclose(_atrous(flat, albedo, normal, depth, demodulate=True), flat, rtol=1e-12)
    expected = tint * _atrous(color / tint, albedo, normal, depth, demodulate=False)
    np.testing.assert_allclose(_atrous(color, albedo, normal, depth, demodulate=True), expected, rtol=1e-12)


def test_demodulation_skips_dark_albedo_and_misses():
    color, albedo, normal, depth = _scene((1, 8, 8), seed=9)
    albedo[:] = 0.0
    np.testing.assert_allclose(_atrous(color, albedo, normal, depth, demodulate=True),
                               _atrous(color, albedo, normal, depth, demodulate=False), rtol=1e-12)
    color, albedo, normal, depth = _scene((1, 8, 8), seed=9)
    depth[:] = -1.0
    np.testing.assert_allclose(_atrous(color, albedo, normal, depth, demodulate=True),
                               _atrous(color, albedo, normal, depth, demodulate=False), rtol=1e-12)


def test_leading_axes_are_independent_images():
    color, albedo, normal, depth = _scene((6, 7, 8), seed=10)
    stacked = [array.reshape(2, 3, *array.shape[1:]) for array in (color, albedo, normal, depth)]
    actual = _atrous(*stacked, demodulate=True)
    assert actual.shape == (2, 3, 7, 8, 3)
    for index in range(6):
        single = _atrous(*(array[index:index + 1] for array in (color, albedo, normal, depth)), demodulate=True)
        np.testing.assert_allclose(actual.reshape(6, 7, 8, 3)[index], single[0], rtol=1e-12)


def test_inputs_are_not_modified():
    arrays = _scene(seed=11)
    copies = tuple(array.copy() for array in arrays)
    _atrous(*arrays, demodulate=True)
    for array, copy in zip(arrays, copies, strict=True):
        np.testing.assert_array_equal(array, copy)


@pytest.mark.parametrize('change,error', [
    (dict(color=np.zeros((1, 4, 4, 3), np.float16)), TypeError),
    (dict(depth=np.zeros((1, 4, 4), np.int32)), TypeError),
    (dict(color=np.zeros((1, 4, 4, 4))), ValueError),
    (dict(albedo=np.zeros((1, 4, 5, 3))), ValueError),
    (dict(depth=np.zeros((1, 4, 5))), ValueError),
    (dict(color=np.zeros((4, 3))), ValueError),
    (dict(iterations=-1), ValueError),
    (dict(iterations=1.0), TypeError),
    (dict(sigma_color=0.0), ValueError),
    (dict(sigma_normal=-1.0), ValueError),
    (dict(sigma_depth=float('nan')), ValueError),
    (dict(sigma_albedo='0.1'), TypeError),
    (dict(demodulate=1), TypeError),
])
def test_atrous_rejects(change, error):
    arguments = dict(color=np.zeros((1, 4, 4, 3)), albedo=np.zeros((1, 4, 4, 3)), normal=np.zeros((1, 4, 4, 3)),
                     depth=np.zeros((1, 4, 4)), iterations=2, demodulate=False, **SIGMAS)
    arguments.update(change)
    with pytest.raises(error):
        reference.atrous(**arguments)


@pytest.mark.parametrize('step,error', [(0, ValueError), (1.5, TypeError), (True, TypeError)])
def test_atrous_step_rejects_steps(step, error):
    color, albedo, normal, depth = _scene((1, 3, 3), seed=12)
    with pytest.raises(error):
        reference.atrous_step(color, albedo, normal, depth, step, **SIGMAS)


def test_sigma_inf_turns_a_term_off():
    color, albedo, normal, depth = _scene((1, 6, 6), seed=13)
    np.testing.assert_allclose(_atrous(color, albedo, normal, depth, sigma_albedo=float('inf')),
                               _atrous(color, np.zeros_like(albedo), normal, depth, sigma_albedo=float('inf')),
                               rtol=1e-12)


# Temporal accumulation


def test_temporal_running_mean_of_accepted_frames():
    rng = np.random.default_rng(20)
    frames = rng.uniform(0.0, 1.0, (6, 2, 4, 5, 3))
    history = np.full(frames.shape[1:], 123.0)
    count = np.zeros(frames.shape[1:-1], np.int32)
    accept = np.ones(count.shape, bool)
    for index, frame in enumerate(frames):
        history, count = reference.temporal(frame, history, count, accept if index else ~accept, 16)
        assert count.dtype == np.int32 and history.dtype == np.float64
        np.testing.assert_array_equal(count, index + 1)
        np.testing.assert_allclose(history, frames[:index + 1].mean(axis=0), rtol=1e-12)


def test_temporal_rejection_restarts_the_mean():
    rng = np.random.default_rng(21)
    frames = rng.uniform(0.0, 1.0, (4, 3, 3, 3)).astype(np.float32)
    count = np.zeros((3, 3), np.int64)
    history = np.zeros((3, 3, 3), np.float32)
    accept = np.ones((3, 3), bool)
    history, count = reference.temporal(frames[0], history, count, accept, 8)
    history, count = reference.temporal(frames[1], history, count, accept, 8)
    rejected = np.zeros((3, 3), bool)
    rejected[1, 2] = True
    history, count = reference.temporal(frames[2], history, count, ~rejected, 8)
    assert history.dtype == np.float32
    np.testing.assert_array_equal(history[1, 2], frames[2, 1, 2])
    assert count[1, 2] == 1 and np.all(count[~rejected] == 3)
    history, count = reference.temporal(frames[3], history, count, accept, 8)
    np.testing.assert_allclose(history[1, 2], frames[2:, 1, 2].mean(axis=0), rtol=1e-5)
    np.testing.assert_allclose(history[~rejected], frames[:, ~rejected].mean(axis=0), rtol=1e-5)


def test_temporal_caps_the_count():
    color = np.ones((1, 2, 3))
    history = np.zeros((1, 2, 3))
    accept = np.ones((1, 2), bool)
    blended, counted = reference.temporal(color, history, np.array([[3, 9]]), accept, 4)
    np.testing.assert_array_equal(counted, [[4, 4]])
    np.testing.assert_allclose(blended, 0.25)
    blended, counted = reference.temporal(color, history, np.array([[2.0, 0.0]]), accept, 1)
    assert counted.dtype == np.float64
    np.testing.assert_array_equal(counted, [[1.0, 1.0]])
    np.testing.assert_array_equal(blended, color)


@pytest.mark.parametrize('change,error', [
    (dict(max_frames=0), ValueError),
    (dict(max_frames=2.0), TypeError),
    (dict(accept=np.ones((2, 3), np.int32)), TypeError),
    (dict(accept=np.ones((3, 2), bool)), ValueError),
    (dict(count=np.full((2, 3), -1)), ValueError),
    (dict(count=np.full((2, 3), 0.5)), ValueError),
    (dict(count=np.ones((2, 3), bool)), TypeError),
    (dict(history=np.zeros((2, 3, 4))), ValueError),
    (dict(color=np.zeros((2, 3, 3), np.int32)), TypeError),
])
def test_temporal_rejects(change, error):
    arguments = dict(color=np.zeros((2, 3, 3)), history=np.zeros((2, 3, 3)), count=np.zeros((2, 3), np.int32),
                     accept=np.ones((2, 3), bool), max_frames=4)
    arguments.update(change)
    with pytest.raises(error):
        reference.temporal(**arguments)


# Reprojection


def _frame(depth, segmentation, xpos=(0.0, 0.0, 0.0), xmat=None):
    nenv, ncam = depth.shape[:2]
    xmat = np.eye(3) if xmat is None else np.asarray(xmat, np.float64)
    return dict(depth=depth, segmentation=segmentation,
                cam_xpos=np.broadcast_to(np.asarray(xpos, np.float64), (nenv, ncam, 3)).copy(),
                cam_xmat=np.broadcast_to(xmat, (nenv, ncam, 3, 3)).copy())


def test_reprojection_identity_for_a_static_pinhole_camera():
    rng = np.random.default_rng(30)
    depth = rng.uniform(1.0, 4.0, (2, 1, 6, 7))
    depth[rng.random(depth.shape) < 0.3] = -1.0
    segmentation = np.where(depth >= 0, rng.integers(0, 3, depth.shape), -1).astype(np.int32)
    xmat = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    current = _frame(depth, segmentation, (1.0, 2.0, 3.0), xmat)
    index = reference.reproject(depth, segmentation, dict(current), current['cam_xpos'], current['cam_xmat'],
                                (5.0,), tolerance=0.02)
    assert index.dtype == np.int64 and index.shape == depth.shape
    np.testing.assert_array_equal(index, np.broadcast_to(np.arange(42).reshape(6, 7), depth.shape))


def test_reprojection_rejects_changed_surfaces_of_a_static_camera():
    depth = np.full((1, 1, 3, 4), 2.0)
    segmentation = np.full(depth.shape, 5, np.int32)
    previous = _frame(depth.copy(), segmentation.copy())
    previous['segmentation'][0, 0, 0, 0] = 6
    previous['depth'][0, 0, 1, 1] = 2.2
    previous['depth'][0, 0, 2, 2] = -1.0
    current = _frame(depth, segmentation)
    index = reference.reproject(depth, segmentation, previous, current['cam_xpos'], current['cam_xmat'], (4.0,),
                                tolerance=0.02)
    expected = np.arange(12).reshape(3, 4)
    expected[0, 0] = expected[1, 1] = expected[2, 2] = -1
    np.testing.assert_array_equal(index[0, 0], expected)


def test_reprojection_of_a_translated_camera_is_a_known_shift():
    height, width, focal = 5, 8, 10.0
    depth = np.full((1, 1, height, width), 2.0)
    segmentation = np.full(depth.shape, 3, np.int32)
    depth[0, 0, 4, 0] = -1.0
    segmentation[0, 0, 4, 0] = -1
    previous = _frame(depth.copy(), segmentation.copy())
    previous['depth'][0, 0, 4, 0] = 2.0
    previous['segmentation'][0, 0, 4, 0] = 3
    previous['segmentation'][0, 0, 2, 5] = 4
    current = _frame(depth, segmentation, (0.4, 0.0, 0.0))
    index = reference.reproject(depth, segmentation, previous, current['cam_xpos'], current['cam_xmat'], (focal,),
                                tolerance=0.02)
    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
    expected = np.where(cols + 2 < width, rows * width + cols + 2, -1)
    expected[2, 3] = -1
    expected[4, 0] = -1
    np.testing.assert_array_equal(index[0, 0], expected)
    previous['depth'][:] = 2.1
    index = reference.reproject(depth, segmentation, previous, current['cam_xpos'], current['cam_xmat'], (focal,),
                                tolerance=0.02)
    assert np.all(index == -1)
    index = reference.reproject(depth, segmentation, previous, current['cam_xpos'], current['cam_xmat'], (focal,),
                                tolerance=0.06)
    assert index[0, 0, 0, 0] == 2


def test_reprojection_of_a_lens_camera_needs_a_still_pose():
    depth = np.full((1, 2, 3, 3), 1.5)
    segmentation = np.zeros(depth.shape, np.int32)
    previous = _frame(depth.copy(), segmentation.copy())
    xpos = np.zeros((1, 2, 3))
    xpos[0, 1, 0] = 0.1
    xmat = np.broadcast_to(np.eye(3), (1, 2, 3, 3)).copy()
    index = reference.reproject(depth, segmentation, previous, xpos, xmat, (None, None), tolerance=0.02)
    np.testing.assert_array_equal(index[0, 0], np.arange(9).reshape(3, 3))
    assert np.all(index[0, 1] == -1)


@pytest.mark.parametrize('change,error', [
    (dict(focal=(1.0, 2.0)), ValueError),
    (dict(focal=(0.0,)), ValueError),
    (dict(focal=5.0), TypeError),
    (dict(tolerance=0.0), ValueError),
    (dict(tolerance='0.1'), TypeError),
    (dict(segmentation=np.zeros((1, 1, 3, 3))), TypeError),
    (dict(depth=np.zeros((1, 3, 3))), ValueError),
    (dict(cam_xpos=np.zeros((1, 3))), ValueError),
    (dict(cam_xmat=np.zeros((1, 1, 3))), ValueError),
    (dict(previous={'depth': np.zeros((1, 1, 3, 3))}), ValueError),
    (dict(previous=[1, 2]), TypeError),
])
def test_reprojection_rejects(change, error):
    depth = np.ones((1, 1, 3, 3))
    segmentation = np.zeros(depth.shape, np.int32)
    current = _frame(depth, segmentation)
    arguments = dict(depth=depth, segmentation=segmentation, previous=dict(current), cam_xpos=current['cam_xpos'],
                     cam_xmat=current['cam_xmat'], focal=(4.0,), tolerance=0.02)
    arguments.update(change)
    with pytest.raises(error):
        reference.reproject(**arguments)


# Kernels against the reference (NKI simulator)


@pytest.mark.simulator
@pytest.mark.parametrize('shape,step', [((1, 5, 7), 1), ((2, 130, 9), 2), ((1, 20, 24), 4), ((3, 6, 33), 8)])
def test_kernel_atrous_step(shape, step):
    from neuron_sim.render.pathtrace.pathtrace_denoise import kernel

    arrays = _scene(shape, seed=step, dtype=np.float32, miss=0.3)
    actual = kernel.atrous_step(*arrays, step, **SIGMAS)
    assert actual.dtype == np.float32 and actual.shape == arrays[0].shape
    np.testing.assert_allclose(actual, reference.atrous_step(*arrays, step, **SIGMAS), rtol=1e-4, atol=1e-4)


@pytest.mark.simulator
@pytest.mark.parametrize('demodulate', [False, True])
def test_kernel_atrous(demodulate):
    from neuron_sim.render.pathtrace.pathtrace_denoise import kernel

    color, albedo, normal, depth = _scene((2, 1, 18, 21), seed=40, dtype=np.float32)
    depth[0, 0, 3, 4] = -5.0
    arguments = dict(iterations=3, demodulate=demodulate, **SIGMAS)
    actual = kernel.atrous(color, albedo, normal, depth, **arguments)
    assert actual.dtype == np.float32 and actual.shape == color.shape
    np.testing.assert_allclose(actual, reference.atrous(color, albedo, normal, depth, **arguments), rtol=1e-4,
                               atol=1e-4)


@pytest.mark.simulator
def test_kernel_atrous_column_blocks(monkeypatch):
    from neuron_sim.render.pathtrace.pathtrace_denoise import kernel

    monkeypatch.setattr(kernel, '_BUDGET', 6000)
    assert kernel._plan(1, 10, 24, 2) == (8, 1)
    arrays = _scene((1, 10, 24), seed=41, dtype=np.float32)
    actual = kernel.atrous_step(*arrays, 2, **SIGMAS)
    np.testing.assert_allclose(actual, reference.atrous_step(*arrays, 2, **SIGMAS), rtol=1e-4, atol=1e-4)


@pytest.mark.simulator
@pytest.mark.parametrize('shape,max_frames', [((1, 4, 5), 16), ((2, 130, 70), 3)])
def test_kernel_temporal(shape, max_frames):
    from neuron_sim.render.pathtrace.pathtrace_denoise import kernel

    rng = np.random.default_rng(max_frames)
    color = rng.uniform(0.0, 2.0, (*shape, 3)).astype(np.float32)
    history = rng.uniform(0.0, 2.0, (*shape, 3)).astype(np.float32)
    count = rng.integers(0, 2 * max_frames, shape).astype(np.int32)
    accept = rng.random(shape) < 0.7
    blended, counted = kernel.temporal(color, history, count, accept, max_frames)
    expected_blended, expected_counted = reference.temporal(color, history, count, accept, max_frames)
    assert blended.dtype == np.float32 and counted.dtype == np.int32
    np.testing.assert_array_equal(counted, expected_counted)
    np.testing.assert_allclose(blended, expected_blended, rtol=1e-5, atol=1e-6)


@pytest.mark.simulator
def test_kernel_checks_builds_and_zero_lanes():
    from neuron_sim.render.pathtrace.pathtrace_denoise import kernel

    arrays = _scene((1, 4, 4), seed=42)
    with pytest.raises(TypeError):
        kernel.atrous_step(*arrays, 1, **SIGMAS)
    with pytest.raises(TypeError):
        kernel.temporal(np.zeros((2, 3)), np.zeros((2, 3)), np.zeros(2, np.int32), np.ones(2, bool), 4)
    with pytest.raises(ValueError):
        kernel.build('median', 8)
    with pytest.raises(ValueError):
        kernel.build('temporal', 0, max_frames=4)
    with pytest.raises(TypeError):
        kernel.build('temporal', 8)
    with pytest.raises(TypeError):
        kernel.build('atrous', 8, step=1, sigma_color=1.0)
    with pytest.raises(ValueError):
        kernel.build('temporal', 8, max_frames=(1 << 24) + 1)
    assert kernel.build('temporal', 8, max_frames=4) is kernel.build('temporal', 8, 1, max_frames=4)
    assert kernel.build('atrous', 8, step=1, **SIGMAS) is kernel.build('atrous', 8, step=1, **SIGMAS)
    zeros = np.zeros((1, 3, 5, 3), np.float32)
    filtered = kernel.atrous(zeros, zeros, zeros, np.zeros((1, 3, 5), np.float32), iterations=2, demodulate=True,
                             **SIGMAS)
    assert np.all(np.isfinite(filtered)) and np.all(filtered == 0.0)
    blended, counted = kernel.temporal(zeros, zeros, np.zeros((1, 3, 5), np.int64), np.zeros((1, 3, 5), bool), 4)
    assert np.all(blended == 0.0) and np.all(counted == 1) and counted.dtype == np.int64
    empty = np.zeros((0, 4, 4, 3), np.float32)
    assert kernel.atrous(empty, empty, empty, np.zeros((0, 4, 4), np.float32), iterations=2, demodulate=False,
                         **SIGMAS).shape == (0, 4, 4, 3)
    assert kernel.atrous_step(*(array.astype(np.float32) for array in arrays), 4, **SIGMAS).dtype == np.float32
