"""Film of the path tracer: accumulation and resolve arithmetic, AOV sums and means, tone curve values, sRGB
encoding values, input checks, and the kernels against the reference in the NKI simulator.
"""

import numpy as np
import pytest

from neuron_sim.render.pathtrace.pathtrace_film import reference
from neuron_sim.render.pathtrace.pathtrace_film.static import ACCUMULATE, AOV, AOV_WIDTH, RESOLVE, TONEMAP


def _samples(nenv=2, nray=7, dtype=np.float32, seed=0):
    rng = np.random.default_rng(seed)
    total = rng.uniform(0.0, 4.0, (nenv, nray, 3)).astype(dtype)
    value = rng.uniform(0.0, 2.0, (nenv, nray, 3)).astype(dtype)
    valid = rng.random((nenv, nray)) < 0.7
    return total, value, valid


def _aov_samples(nenv=2, nray=7, dtype=np.float32, seed=0):
    """Random AOV inputs: running sums, unit normals, positive depths, and hit and valid masks."""
    rng = np.random.default_rng(seed)
    total = rng.uniform(0.0, 3.0, (nenv, nray, AOV_WIDTH)).astype(dtype)
    albedo = rng.uniform(0.0, 1.0, (nenv, nray, 3)).astype(dtype)
    normal = rng.normal(size=(nenv, nray, 3))
    normal = (normal / np.linalg.norm(normal, axis=-1, keepdims=True)).astype(dtype)
    depth = rng.uniform(0.1, 10.0, (nenv, nray)).astype(dtype)
    hit = rng.random((nenv, nray)) < 0.7
    valid = rng.random((nenv, nray)) < 0.8
    return total, albedo, normal, depth, hit, valid


def _filmic(x):
    """The filmic curve of Narkowicz (2015) in float64, written out independently of the module."""
    x = np.maximum(np.asarray(x, np.float64), 0.0)
    return np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)


def test_bindings():
    assert ACCUMULATE.reads == ('total', 'value', 'valid') and ACCUMULATE.writes == ('total',)
    assert RESOLVE.reads == ('total',) and RESOLVE.writes == ('linear',)
    assert AOV.reads == ('total', 'albedo', 'normal', 'depth', 'hit') and AOV.writes == ('out_total',)
    assert TONEMAP.reads == ('linear',) and TONEMAP.writes == ('display',)
    assert AOV_WIDTH == 8


def test_accumulate_adds_valid_lanes_only():
    total, value, valid = _samples()
    before = total.copy()
    actual = reference.accumulate(total, value, valid)
    assert actual.dtype == np.float32 and actual.shape == total.shape
    np.testing.assert_array_equal(actual[valid], total[valid] + value[valid])
    np.testing.assert_array_equal(actual[~valid], total[~valid])
    np.testing.assert_array_equal(total, before)


def test_accumulate_sums_many_samples():
    total = np.zeros((1, 3, 3), np.float64)
    valid = np.array([[True, False, True]])
    for sample in range(5):
        total = reference.accumulate(total, np.full((1, 3, 3), sample + 1.0), valid)
    np.testing.assert_array_equal(total[0, :, 0], [15.0, 0.0, 15.0])
    assert total.dtype == np.float64


def test_resolve_divides_by_count_and_applies_exposure():
    total, _, _ = _samples()
    actual = reference.resolve(total, 16, 2.0)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, total * np.float32(0.125))
    np.testing.assert_allclose(reference.resolve(total.astype(np.float64), 3, 1.0), total.astype(np.float64) / 3.0,
                               rtol=1e-12)
    np.testing.assert_array_equal(reference.resolve(total, 4, 0.0), 0)


@pytest.mark.parametrize('count,exposure,error', [
    (0, 1.0, ValueError),
    (-2, 1.0, ValueError),
    (4, -1.0, ValueError),
    (4, float('nan'), ValueError),
    (True, 1.0, TypeError),
    ('4', 1.0, TypeError),
])
def test_resolve_rejects(count, exposure, error):
    total, _, _ = _samples()
    with pytest.raises(error):
        reference.resolve(total, count, exposure)


@pytest.mark.parametrize('arguments,error', [
    ((np.zeros((2, 7, 3), np.float16), np.zeros((2, 7, 3), np.float32), np.ones((2, 7), bool)), TypeError),
    ((np.zeros((2, 7, 3), np.float32), np.zeros((2, 6, 3), np.float32), np.ones((2, 7), bool)), ValueError),
    ((np.zeros((2, 7, 3), np.float32), np.zeros((2, 7, 3), np.float32), np.ones((2, 7), np.int32)), TypeError),
    ((np.zeros((2, 7, 3), np.float32), np.zeros((2, 7, 3), np.float32), np.ones(7, bool)), ValueError),
    ((np.zeros((2, 7, 4), np.float32), np.zeros((2, 7, 4), np.float32), np.ones((2, 7), bool)), ValueError),
])
def test_accumulate_rejects(arguments, error):
    with pytest.raises(error):
        reference.accumulate(*arguments)


# AOV sums and means


def test_accumulate_aov_adds_hit_samples_only():
    total, albedo, normal, depth, hit, valid = _aov_samples()
    before = total.copy()
    actual = reference.accumulate_aov(total, albedo, normal, depth, hit, valid)
    assert actual.dtype == np.float32 and actual.shape == total.shape
    added = valid & hit
    sample = np.concatenate((albedo, normal, depth[..., None], np.ones((*depth.shape, 1), np.float32)), axis=-1)
    np.testing.assert_array_equal(actual[added], total[added] + sample[added])
    np.testing.assert_array_equal(actual[~added], total[~added])
    np.testing.assert_array_equal(total, before)


def test_accumulate_aov_ignores_masked_lanes_whatever_they_hold():
    total, albedo, normal, depth, hit, valid = _aov_samples(seed=1)
    masked = ~(valid & hit)
    albedo[masked] = np.nan
    normal[masked] = np.inf
    depth[masked] = np.nan
    actual = reference.accumulate_aov(total, albedo, normal, depth, hit, valid)
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(actual[masked], total[masked])


def test_accumulate_aov_dtype_is_the_common_float():
    total, albedo, normal, depth, hit, valid = _aov_samples()
    actual = reference.accumulate_aov(total.astype(np.float64), albedo, normal, depth, hit, valid)
    assert actual.dtype == np.float64


def test_resolve_aov_means_over_hit_samples():
    total = np.zeros((1, 3, AOV_WIDTH), np.float64)
    albedos = ([0.2, 0.4, 0.6], [0.4, 0.2, 0.0], [1.0, 1.0, 1.0])
    normals = ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    depths = (2.0, 4.0, 9.0)
    hits = (np.array([[True, False, True]]), np.array([[True, False, True]]), np.array([[False, False, True]]))
    valid = np.ones((1, 3), bool)
    for albedo, normal, depth, hit in zip(albedos, normals, depths, hits, strict=True):
        total = reference.accumulate_aov(total, np.tile(albedo, (1, 3, 1)), np.tile(normal, (1, 3, 1)),
                                         np.full((1, 3), depth), hit, valid)
    albedo, normal, depth = reference.resolve_aov(total)
    assert albedo.shape == (1, 3, 3) and normal.shape == (1, 3, 3) and depth.shape == (1, 3)
    assert albedo.dtype == normal.dtype == depth.dtype == np.float64
    np.testing.assert_allclose(albedo[0, 0], [0.3, 0.3, 0.3], rtol=1e-12)
    np.testing.assert_allclose(normal[0, 0], np.array([0.0, 1.0, 1.0]) / np.sqrt(2.0), rtol=1e-12)
    assert depth[0, 0] == 3.0
    np.testing.assert_array_equal(albedo[0, 1], 0)
    np.testing.assert_array_equal(normal[0, 1], 0)
    assert depth[0, 1] == -1.0
    np.testing.assert_allclose(albedo[0, 2], [1.6 / 3, 1.6 / 3, 1.6 / 3], rtol=1e-12)
    np.testing.assert_allclose(normal[0, 2], [0.0, 1.0 / np.sqrt(5.0), 2.0 / np.sqrt(5.0)], rtol=1e-12)
    np.testing.assert_allclose(depth[0, 2], 5.0, rtol=1e-12)


def test_resolve_aov_normal_is_unit_or_zero():
    total = np.zeros((4, AOV_WIDTH), np.float32)
    total[0, 3:6] = [3.0, 0.0, 4.0]
    total[1, 3:6] = [1.0, 0.0, 0.0]
    total[1, 7] = 2.0
    total[2, 3:6] = [0.0, 0.0, 0.0]
    total[2, 7] = 1.0
    total[3, 3:6] = [0.0, -2.0, 0.0]
    total[3, 7] = 2.0
    total[0, 7] = 5.0
    albedo, normal, depth = reference.resolve_aov(total)
    assert normal.dtype == np.float32
    np.testing.assert_allclose(normal, [[0.6, 0.0, 0.8], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
                               rtol=1e-6)
    np.testing.assert_array_equal(depth, 0)
    assert np.isfinite(albedo).all()


def test_resolve_aov_of_zero_sums_has_no_hit():
    albedo, normal, depth = reference.resolve_aov(np.zeros((2, 5, AOV_WIDTH), np.float32))
    np.testing.assert_array_equal(albedo, 0)
    np.testing.assert_array_equal(normal, 0)
    np.testing.assert_array_equal(depth, -1)


@pytest.mark.parametrize('arguments,error', [
    (dict(total=np.zeros((2, 7, 3), np.float32)), ValueError),
    (dict(total=np.zeros((2, 7, AOV_WIDTH), np.int32)), TypeError),
    (dict(albedo=np.zeros((2, 6, 3), np.float32)), ValueError),
    (dict(normal=np.zeros((2, 7, 3), np.float16)), TypeError),
    (dict(depth=np.zeros((2, 7, 1), np.float32)), ValueError),
    (dict(hit=np.ones((2, 7), np.float32)), TypeError),
    (dict(valid=np.ones(7, bool)), ValueError),
])
def test_accumulate_aov_rejects(arguments, error):
    names = ('total', 'albedo', 'normal', 'depth', 'hit', 'valid')
    case = dict(zip(names, _aov_samples(), strict=True))
    case.update(arguments)
    with pytest.raises(error):
        reference.accumulate_aov(**case)


@pytest.mark.parametrize('total,error', [
    (np.zeros((2, 7, 3), np.float32), ValueError),
    (np.zeros((2, 7, AOV_WIDTH), np.int64), TypeError),
])
def test_resolve_aov_rejects(total, error):
    with pytest.raises(error):
        reference.resolve_aov(total)


# Tone curves


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_tonemap_none_is_the_identity(dtype):
    linear = np.random.default_rng(2).uniform(-1.0, 5.0, (2, 1, 4, 5, 3)).astype(dtype)
    assert reference.tonemap(linear, 'none') is linear
    np.testing.assert_array_equal(reference.encode_srgb(reference.tonemap(linear, 'none')),
                                  reference.encode_srgb(linear))


def test_tonemap_filmic_known_values():
    linear = np.array([[0.0, 0.18, 1.0], [2.0, 10.0, 100.0]], np.float64)
    actual = reference.tonemap(linear, 'filmic')
    assert actual.dtype == np.float64 and actual.shape == linear.shape
    np.testing.assert_allclose(actual, _filmic(linear), rtol=1e-12)
    assert actual[0, 0] == 0.0
    np.testing.assert_allclose(actual[0, 1], 0.086724 / 0.324932, rtol=1e-5)
    np.testing.assert_allclose(actual[0, 2], 2.54 / 3.16, rtol=1e-12)
    np.testing.assert_array_equal(actual[1, 1:], 1.0)


def test_tonemap_filmic_clips_and_keeps_float32():
    linear = np.array([[-3.0, -np.inf, np.inf], [7.0, 8.0, 1e30]], np.float32)
    actual = reference.tonemap(linear, 'filmic')
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual[0, :2], 0.0)
    np.testing.assert_array_equal(actual[0, 2], 1.0)
    np.testing.assert_array_equal(actual[1, 1:], 1.0)
    assert 0.99 < actual[1, 0] < 1.0
    np.testing.assert_allclose(actual, _filmic(np.nan_to_num(linear, posinf=1e30, neginf=-1e30)), rtol=1e-6)


def test_tonemap_filmic_is_monotonic_and_bounded():
    ramp = np.repeat(np.linspace(0.0, 20.0, 20001)[:, None], 3, axis=-1)
    display = reference.tonemap(ramp, 'filmic')[:, 0]
    assert (np.diff(display) >= 0).all()
    assert display[0] == 0.0 and display[-1] == 1.0
    assert ((display >= 0) & (display <= 1)).all()


def test_tonemap_filmic_is_finite_for_zero_and_large_input():
    linear = np.zeros((1, 4, 3), np.float32)
    linear[0, 1] = np.finfo(np.float32).max
    assert np.isfinite(reference.tonemap(linear, 'filmic')).all()


@pytest.mark.parametrize('linear,curve,error', [
    (np.zeros((2, 3), np.float32), 'aces', ValueError),
    (np.zeros((2, 3), np.float32), None, TypeError),
    (np.zeros((2, 3), np.int32), 'filmic', TypeError),
    (np.zeros((2, 4), np.float32), 'filmic', ValueError),
    (np.zeros((2, 4), np.float32), 'none', ValueError),
])
def test_tonemap_rejects(linear, curve, error):
    with pytest.raises(error):
        reference.tonemap(linear, curve)


# sRGB encoding


def test_encode_srgb_known_values():
    linear = np.array([0.0, 1.0, 0.5, 0.0031308, 0.18, 0.001], np.float32)
    actual = reference.encode_srgb(linear)
    assert actual.dtype == np.uint8 and actual.shape == linear.shape
    assert actual[0] == 0 and actual[1] == 255 and actual[2] == 188
    assert actual[3] == 10          # 12.92 * 0.0031308 * 255 = 10.3 on both sides of the knee
    assert actual[4] == 118         # 1.055 * 0.18^(1/2.4) - 0.055 = 0.4614
    assert actual[5] == 3           # 12.92 * 0.001 * 255 = 3.29


def test_encode_srgb_is_continuous_at_the_knee():
    knee = 0.0031308
    below, at, above = reference.encode_srgb(np.array([knee * (1 - 1e-6), knee, knee * (1 + 1e-6)]))
    assert below == at == above


def test_encode_srgb_clips_and_keeps_the_shape():
    linear = np.array([[-1.0, 2.0, np.inf], [-np.inf, np.nan, 0.999]], np.float64)
    actual = reference.encode_srgb(linear)
    assert actual.dtype == np.uint8 and actual.shape == (2, 3)
    np.testing.assert_array_equal(actual, [[0, 255, 255], [0, 0, 255]])
    image = np.random.default_rng(3).uniform(-0.5, 1.5, (2, 1, 4, 5, 3)).astype(np.float32)
    assert reference.encode_srgb(image).shape == image.shape


def test_encode_srgb_is_monotonic():
    ramp = np.linspace(0.0, 1.0, 4097)
    codes = reference.encode_srgb(ramp).astype(int)
    assert (np.diff(codes) >= 0).all()
    assert codes[0] == 0 and codes[-1] == 255
    assert set(range(256)) <= set(codes.tolist())


def test_encode_srgb_rejects_non_numbers():
    with pytest.raises(TypeError):
        reference.encode_srgb(np.array([True, False]))


# Kernels against the reference (NKI simulator)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,nray', [(1, 5), (3, 130), (2, 128 * 64 + 3)])
def test_kernel_accumulate(nenv, nray):
    from neuron_sim.render.pathtrace.pathtrace_film import kernel

    total, value, valid = _samples(nenv, nray, seed=nenv)
    actual = kernel.accumulate(total, value, valid)
    assert actual.dtype == np.float32 and actual.shape == total.shape
    np.testing.assert_array_equal(actual, reference.accumulate(total, value, valid))


@pytest.mark.simulator
@pytest.mark.parametrize('count,exposure', [(1, 1.0), (16, 2.0), (3, 0.7)])
def test_kernel_resolve(count, exposure):
    from neuron_sim.render.pathtrace.pathtrace_film import kernel

    total, _, _ = _samples(2, 300, seed=count)
    actual = kernel.resolve(total, count, exposure)
    assert actual.dtype == np.float32 and actual.shape == total.shape
    np.testing.assert_allclose(actual, reference.resolve(total, count, exposure), rtol=1e-6)


@pytest.mark.simulator
def test_kernel_checks_and_builds():
    from neuron_sim.render.pathtrace.pathtrace_film import kernel

    total, value, valid = _samples(dtype=np.float64)
    with pytest.raises(TypeError):
        kernel.accumulate(total, value, valid)
    with pytest.raises(TypeError):
        kernel.resolve(total, 4, 1.0)
    with pytest.raises(ValueError):
        kernel.resolve(total.astype(np.float32), 0, 1.0)
    assert kernel.build('accumulate', 1) is kernel.build('accumulate', 1)
    assert kernel.build('resolve', 1, count=4, exposure=1) is kernel.build('resolve', 1, count=4.0, exposure=1.0)
    with pytest.raises(TypeError):
        kernel.build('resolve', 1, count=4)
    with pytest.raises(TypeError):
        kernel.build('accumulate', 1, count=4)
    with pytest.raises(ValueError):
        kernel.build('encode', 1)
    empty = np.zeros((0, 4, 3), np.float32)
    assert kernel.accumulate(empty, empty, np.zeros((0, 4), bool)).shape == (0, 4, 3)
    assert kernel.resolve(empty, 2, 1.0).shape == (0, 4, 3)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,nray', [(1, 5), (3, 130), (2, 128 * 64 + 3)])
def test_kernel_accumulate_aov(nenv, nray):
    from neuron_sim.render.pathtrace.pathtrace_film import kernel

    total, albedo, normal, depth, hit, valid = _aov_samples(nenv, nray, seed=nenv + 10)
    masked = ~(valid & hit)
    albedo[masked] = np.nan
    depth[masked] = np.inf
    actual = kernel.accumulate_aov(total, albedo, normal, depth, hit, valid)
    assert actual.dtype == np.float32 and actual.shape == total.shape
    np.testing.assert_array_equal(actual, reference.accumulate_aov(total, albedo, normal, depth, hit, valid))


@pytest.mark.simulator
def test_kernel_tonemap_filmic():
    from neuron_sim.render.pathtrace.pathtrace_film import kernel

    rng = np.random.default_rng(20)
    linear = np.concatenate((rng.uniform(-0.5, 2.0, 3 * 400), rng.uniform(2.0, 40.0, 3 * 40),
                             [0.0, 1.0, 7.0, 16.0, 1e6, np.inf])).astype(np.float32).reshape(2, -1, 3)
    actual = kernel.tonemap(linear, 'filmic')
    assert actual.dtype == np.float32 and actual.shape == linear.shape
    np.testing.assert_allclose(actual, reference.tonemap(linear, 'filmic'), rtol=1e-5, atol=1e-6)
    image = rng.uniform(0.0, 3.0, (1, 2, 5, 7, 3)).astype(np.float32)
    np.testing.assert_allclose(kernel.tonemap(image, 'filmic'), reference.tonemap(image, 'filmic'), rtol=1e-5,
                               atol=1e-6)


@pytest.mark.simulator
def test_kernel_tonemap_none_is_the_identity():
    from neuron_sim.render.pathtrace.pathtrace_film import kernel

    linear = np.random.default_rng(21).uniform(-1.0, 4.0, (2, 9, 3)).astype(np.float32)
    assert kernel.tonemap(linear, 'none') is linear
    with pytest.raises(TypeError):
        kernel.tonemap(linear.astype(np.float64), 'none')


@pytest.mark.simulator
def test_kernels_are_finite_on_zero_lanes():
    from neuron_sim.render.pathtrace.pathtrace_film import kernel

    zeros3 = np.zeros((2, 140, 3), np.float32)
    lanes = np.zeros((2, 140), bool)
    assert np.isfinite(kernel.accumulate(zeros3, zeros3, lanes)).all()
    assert np.isfinite(kernel.resolve(zeros3, 4, 1.0)).all()
    total = np.zeros((2, 140, AOV_WIDTH), np.float32)
    zeros1 = np.zeros((2, 140), np.float32)
    np.testing.assert_array_equal(kernel.accumulate_aov(total, zeros3, zeros3, zeros1, lanes, lanes), 0)
    np.testing.assert_array_equal(kernel.accumulate_aov(total, zeros3, zeros3, zeros1, ~lanes, ~lanes)[..., 7], 1)
    np.testing.assert_array_equal(kernel.tonemap(zeros3, 'filmic'), 0)


@pytest.mark.simulator
def test_kernel_builds_aov_and_tonemap():
    from neuron_sim.render.pathtrace.pathtrace_film import kernel

    aov = kernel.build('aov', 1)
    assert aov is kernel.build('aov', 1)
    assert aov.reads == AOV.reads and aov.writes == AOV.writes
    assert [tuple(shape) for shape in aov.shapes] == [(128, 1, 1, AOV_WIDTH), (128, 1, 1, 3), (128, 1, 1, 3),
                                                      (128, 1, 1, 1), (128, 1, 1, 1)]
    filmic = kernel.build('tonemap', 2, curve='filmic')
    assert filmic is kernel.build('tonemap', 2, curve='filmic')
    assert filmic is not kernel.build('tonemap', 2, curve='none')
    assert filmic.reads == TONEMAP.reads and filmic.writes == TONEMAP.writes
    with pytest.raises(TypeError):
        kernel.build('tonemap', 1)
    with pytest.raises(ValueError):
        kernel.build('tonemap', 1, curve='aces')
    with pytest.raises(TypeError):
        kernel.build('aov', 1, curve='filmic')
    total, albedo, normal, depth, hit, valid = _aov_samples(dtype=np.float64)
    with pytest.raises(TypeError):
        kernel.accumulate_aov(total, albedo, normal, depth, hit, valid)
    with pytest.raises(TypeError):
        kernel.tonemap(np.zeros((2, 3), np.float64), 'filmic')
    empty = np.zeros((0, 4, AOV_WIDTH), np.float32)
    three = np.zeros((0, 4, 3), np.float32)
    lanes = np.zeros((0, 4), bool)
    assert kernel.accumulate_aov(empty, three, three, np.zeros((0, 4), np.float32), lanes, lanes).shape == empty.shape
    assert kernel.tonemap(three, 'filmic').shape == three.shape
