"""Environment light of the path tracer: importance tables built on the host, the equirectangular mapping, sampling
and evaluation in NumPy, and the kernels against the reference in the NKI simulator.

The host reads only the fields of a ``PathEnvironment`` and of its ``PathImage``, so most tests pass plain
namespaces with those fields.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.render.pathtrace.pathtrace_environment import host, reference
from neuron_sim.render.pathtrace.pathtrace_environment.static import (
    EVALUATE, MIN_COLS, MIN_ROWS, SAMPLE, EnvironmentTable,
)


def _environment(color=(1., 1., 1.), image=None, strength=1., rotation=0., texels=2048):
    return SimpleNamespace(color=color, image=image, strength=strength, rotation=rotation, texels=texels)


def _image(pixels, srgb=True):
    return SimpleNamespace(pixels=pixels, srgb=srgb)


def _random_table(rows=16, cols=32, rotation=0., seed=0):
    rng = np.random.default_rng(seed)
    pixels = rng.uniform(0.1, 2.0, (rows, cols, 3)).astype(np.float32)
    return host.table(_environment(image=_image(pixels, srgb=False), rotation=rotation))


def _uniform_directions(count, seed=1):
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=(count, 3))
    return direction / np.linalg.norm(direction, axis=-1, keepdims=True)


def test_bindings():
    assert SAMPLE.reads == ('u',) and SAMPLE.writes == ('direction', 'radiance', 'pdf')
    assert EVALUATE.reads == ('direction',) and EVALUATE.writes == ('radiance', 'pdf')
    assert (MIN_ROWS, MIN_COLS) == (32, 64)


# Host tables


def test_table_shapes_and_dtypes():
    table = _random_table()
    assert isinstance(table, EnvironmentTable)
    rows, cols = table.density.shape
    assert rows >= MIN_ROWS and cols >= MIN_COLS
    assert table.image.shape == (rows, cols, 3) and table.image.dtype == np.float32
    assert table.axes.shape == (3, 3) and table.axes.dtype == np.float64
    assert table.row_cdf.shape == (rows + 1,) and table.row_cdf.dtype == np.float64
    assert table.col_cdf.shape == (rows, cols + 1) and table.col_cdf.dtype == np.float64
    assert table.density.dtype == np.float64


def test_cdfs_are_monotone_and_end_at_one():
    table = _random_table(seed=3)
    assert table.row_cdf[0] == 0. and table.row_cdf[-1] == 1.
    assert np.all(np.diff(table.row_cdf) > 0)
    np.testing.assert_array_equal(table.col_cdf[:, 0], 0.)
    np.testing.assert_array_equal(table.col_cdf[:, -1], 1.)
    assert np.all(np.diff(table.col_cdf, axis=1) > 0)
    np.testing.assert_allclose(table.density.mean(), 1., rtol=1e-12)


def test_constant_colour_rows_are_weighted_by_sin_theta():
    table = host.table(_environment(color=(0.5, 1.0, 2.0), strength=3.))
    rows, cols = table.density.shape
    assert (rows, cols) == (MIN_ROWS, MIN_COLS)
    np.testing.assert_allclose(table.image, np.broadcast_to(np.float32([1.5, 3.0, 6.0]), (rows, cols, 3)))
    sine = np.sin(np.pi * (np.arange(rows) + 0.5) / rows)
    # The floor of 1e-6 of the mean weight moves the polar rows by about 1e-5 relative.
    np.testing.assert_allclose(np.diff(table.row_cdf), sine / sine.sum(), rtol=1e-4)
    np.testing.assert_allclose(table.density, np.broadcast_to((sine / sine.mean())[:, None], (rows, cols)),
                               rtol=1e-4)
    np.testing.assert_allclose(table.col_cdf, np.broadcast_to(np.linspace(0., 1., cols + 1), (rows, cols + 1)),
                               atol=1e-12)


def test_dark_texels_stay_reachable():
    pixels = np.zeros((32, 64, 3), np.float32)
    pixels[10:12, 20:24] = 5.
    table = host.table(_environment(image=_image(pixels, srgb=False)))
    assert np.all(table.density > 0)
    assert np.all(np.diff(table.row_cdf) > 0)


def test_black_environment_samples_the_sphere():
    table = host.table(_environment(color=(0., 0., 0.)))
    assert np.all(np.isfinite(table.density)) and np.all(table.density > 0)
    np.testing.assert_array_equal(table.image, 0.)
    u = np.random.default_rng(2).random((1000, 2))
    direction, radiance, pdf = reference.sample(table, u, np.ones(1000, bool))
    np.testing.assert_allclose(np.linalg.norm(direction, axis=-1), 1., rtol=1e-12)
    np.testing.assert_array_equal(radiance, 0.)
    assert np.all(np.isfinite(pdf)) and np.all(pdf > 0)


def test_downsampling_keeps_the_mean():
    rng = np.random.default_rng(4)
    pixels = rng.uniform(0., 4., (128, 256, 3)).astype(np.float32)
    table = host.table(_environment(color=(1., 0.5, 2.), image=_image(pixels, srgb=False)))
    assert table.image.shape == (32, 64, 3)
    np.testing.assert_allclose(table.image.mean(axis=(0, 1)),
                               pixels.astype(np.float64).mean(axis=(0, 1)) * [1., 0.5, 2.], rtol=1e-5)
    np.testing.assert_allclose(table.image[0, 0], pixels[:4, :4].astype(np.float64).mean(axis=(0, 1)) * [1., 0.5, 2.],
                               rtol=1e-5)


def test_downsampling_odd_sizes_and_texel_budget():
    pixels = np.ones((65, 131, 3), np.float32)
    table = host.table(_environment(image=_image(pixels, srgb=False), texels=600))
    rows, cols = table.density.shape
    assert rows % 17 == 0 and cols % 33 == 0
    np.testing.assert_allclose(table.image, 1., rtol=1e-6)


def test_small_images_are_repeated_up_to_the_minimum_size():
    pixels = np.arange(4 * 8 * 3, dtype=np.float32).reshape(4, 8, 3)
    table = host.table(_environment(image=_image(pixels, srgb=False)))
    assert table.image.shape == (32, 64, 3)
    np.testing.assert_array_equal(table.image[::8, ::8], pixels)
    np.testing.assert_array_equal(table.image[7::8, 7::8], pixels)


def test_uint8_images_are_decoded():
    from neuron_sim.render.pathtrace.pathtrace_scene.host import decode_srgb

    pixels = np.full((32, 64, 3), 128, np.uint8)
    encoded = host.table(_environment(image=_image(pixels, srgb=True)))
    raw = host.table(_environment(image=_image(pixels, srgb=False)))
    np.testing.assert_allclose(encoded.image, decode_srgb(128 / 255), rtol=1e-6)
    np.testing.assert_allclose(raw.image, 128 / 255, rtol=1e-6)


def test_float_images_stay_linear_even_when_marked_srgb():
    pixels = np.full((32, 64, 3), 7.5, np.float32)
    table = host.table(_environment(image=_image(pixels, srgb=True)))
    np.testing.assert_allclose(table.image, 7.5)


def test_channels():
    gray = np.full((32, 64), 0.25, np.float32)
    np.testing.assert_allclose(host.table(_environment(image=_image(gray, srgb=False))).image, 0.25)
    single = np.full((32, 64, 1), 0.5, np.float32)
    np.testing.assert_allclose(host.table(_environment(image=_image(single, srgb=False))).image, 0.5)
    rgba = np.zeros((32, 64, 4), np.float32)
    rgba[..., :3] = (0.1, 0.2, 0.3)
    rgba[..., 3] = 9.
    np.testing.assert_allclose(host.table(_environment(image=_image(rgba, srgb=False))).image[5, 5],
                               (0.1, 0.2, 0.3), rtol=1e-6)


def test_rotation_axes():
    table = host.table(_environment(rotation=90.))
    np.testing.assert_allclose(table.axes, [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], atol=1e-15)
    np.testing.assert_allclose(host.table(_environment()).axes, np.eye(3))


@pytest.mark.parametrize('settings,error', [
    ({'texels': 0}, ValueError),
    ({'texels': 2.5}, ValueError),
    ({'texels': True}, ValueError),
    ({'strength': -1.}, ValueError),
    ({'strength': float('nan')}, ValueError),
    ({'rotation': float('inf')}, ValueError),
    ({'color': (1., 1.)}, ValueError),
    ({'color': (1., -1., 1.)}, ValueError),
    ({'image': _image(np.ones((4, 8, 2), np.float32))}, ValueError),
    ({'image': _image(np.full((4, 8, 3), -1., np.float32), srgb=False)}, ValueError),
    ({'image': _image(np.full((4, 8, 3), np.inf, np.float32), srgb=False)}, ValueError),
    ({'image': _image(np.ones((4, 8, 3), np.int16))}, TypeError),
])
def test_table_rejects(settings, error):
    with pytest.raises(error):
        host.table(_environment(**settings))


def test_table_from_the_settings_classes():
    from neuron_sim.render.pathtrace.pathtrace_scene.static import PathEnvironment, PathImage

    pixels = np.full((8, 16, 3), 0.5, np.float32)
    setting = PathEnvironment(color=(1., 0.5, 0.25), image=PathImage(pixels, srgb=False), strength=2., rotation=30.)
    table = host.table(setting)
    np.testing.assert_allclose(table.image[0, 0], (1., 0.5, 0.25), rtol=1e-6)
    np.testing.assert_allclose(table.axes[:2, 0], (np.cos(np.radians(30.)), np.sin(np.radians(30.))))


# Mapping


def test_uv_direction_round_trip():
    rng = np.random.default_rng(5)
    table = _random_table(rotation=37.)
    u = rng.uniform(0.01, 0.99, 500)
    v = rng.uniform(0.01, 0.99, 500)
    direction = reference.direction_of(table, u, v)
    np.testing.assert_allclose(np.linalg.norm(direction, axis=-1), 1., rtol=1e-12)
    back_u, back_v = reference.uv_of(table, direction)
    np.testing.assert_allclose(back_u, u, atol=1e-12)
    np.testing.assert_allclose(back_v, v, atol=1e-12)


def test_mapping_conventions():
    table = _random_table()
    np.testing.assert_allclose(reference.direction_of(table, 0.3, 0.), (0., 0., 1.), atol=1e-15)
    np.testing.assert_allclose(reference.direction_of(table, 0.3, 1.), (0., 0., -1.), atol=1e-15)
    np.testing.assert_allclose(reference.direction_of(table, 0., 0.5), (-1., 0., 0.), atol=1e-15)
    np.testing.assert_allclose(reference.direction_of(table, 0.5, 0.5), (1., 0., 0.), atol=1e-15)
    np.testing.assert_allclose(reference.direction_of(table, 0.75, 0.5), (0., 1., 0.), atol=1e-15)
    u, v = reference.uv_of(table, np.array([-1., 0., 0.]))
    assert 0. <= u < 1. and v == pytest.approx(0.5)


def test_rotation_turns_the_lookup_about_z():
    still = _random_table(rotation=0.)
    turned = _random_table(rotation=90.)
    local = _uniform_directions(200)
    world = local @ turned.axes.T
    valid = np.ones(200, bool)
    for expected, actual in zip(reference.evaluate(still, local, valid), reference.evaluate(turned, world, valid),
                                strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-12)


# Sampling and evaluation


def test_pdf_integrates_to_one_over_the_sphere():
    table = _random_table(seed=6)
    count = 100_000
    _, pdf = reference.evaluate(table, _uniform_directions(count, seed=7), np.ones(count, bool))
    assert pdf.mean() * 4. * np.pi == pytest.approx(1., rel=0.02)


def test_samples_integrate_the_solid_angle():
    table = _random_table(seed=8)
    count = 100_000
    u = np.random.default_rng(9).random((count, 2))
    _, _, pdf = reference.sample(table, u, np.ones(count, bool))
    assert np.all(pdf > 0)
    assert np.mean(1. / pdf) == pytest.approx(4. * np.pi, rel=0.02)


def test_evaluate_repeats_the_sample_pdf():
    table = _random_table(rotation=20., seed=10)
    count = 20_000
    u = np.random.default_rng(11).random((count, 2))
    valid = np.ones(count, bool)
    direction, radiance, pdf = reference.sample(table, u, valid)
    again, again_pdf = reference.evaluate(table, direction, valid)
    same = np.isclose(again_pdf, pdf, rtol=1e-9) & np.all(again == radiance, axis=-1)
    assert same.mean() > 0.999


def test_sample_follows_the_image():
    pixels = np.full((32, 64, 3), 0.01, np.float32)
    pixels[8:12, 40:44] = 100.
    table = host.table(_environment(image=_image(pixels, srgb=False)))
    u = np.random.default_rng(12).random((5000, 2))
    _, radiance, _ = reference.sample(table, u, np.ones(5000, bool))
    assert np.mean(radiance[:, 0] > 50.) > 0.95


def test_invalid_lanes_and_dtypes():
    table = _random_table()
    rng = np.random.default_rng(13)
    valid = rng.random((2, 9)) < 0.5
    for dtype in (np.float32, np.float64):
        u = rng.random((2, 9, 2)).astype(dtype)
        direction, radiance, pdf = reference.sample(table, u, valid)
        assert direction.dtype == radiance.dtype == pdf.dtype == dtype
        assert direction.shape == (2, 9, 3) and radiance.shape == (2, 9, 3) and pdf.shape == (2, 9)
        np.testing.assert_array_equal(direction[~valid], 0.)
        np.testing.assert_array_equal(radiance[~valid], 0.)
        np.testing.assert_array_equal(pdf[~valid], 0.)
        assert np.all(pdf[valid] > 0)
        radiance, pdf = reference.evaluate(table, _uniform_directions(18).reshape(2, 9, 3).astype(dtype), valid)
        assert radiance.dtype == pdf.dtype == dtype
        np.testing.assert_array_equal(radiance[~valid], 0.)
        np.testing.assert_array_equal(pdf[~valid], 0.)


def test_pdf_is_zero_at_the_poles():
    table = _random_table()
    radiance, pdf = reference.evaluate(table, np.array([[0., 0., 1.], [0., 0., -1.]]), np.ones(2, bool))
    np.testing.assert_array_equal(pdf, 0.)
    assert np.all(radiance > 0)


@pytest.mark.parametrize('arguments,error', [
    (('table', np.zeros((3, 2)), np.ones(3, bool)), TypeError),
    ((None, np.zeros((3, 3)), np.ones(3, bool)), ValueError),
    ((None, np.zeros((3, 2), np.float16), np.ones(3, bool)), TypeError),
    ((None, np.zeros((3, 2)), np.ones(3, np.int32)), TypeError),
    ((None, np.zeros((3, 2)), np.ones(4, bool)), ValueError),
])
def test_sample_rejects(arguments, error):
    table, u, valid = arguments
    with pytest.raises(error):
        reference.sample(_random_table() if table is None else table, u, valid)


# Kernels against the reference (NKI simulator)


@pytest.mark.simulator
def test_constants_layout():
    from neuron_sim.render.pathtrace.pathtrace_environment import kernel

    table = _random_table()
    rows, cols = table.density.shape
    values = kernel.constants(table)
    assert set(values) == {'row_cdf', 'packed'}
    assert values['row_cdf'].shape == (1, rows + 1) and values['row_cdf'].dtype == np.float32
    packed = values['packed'][0]
    assert packed.dtype == np.float32 and packed.size == rows * (cols + 1) + 4 * rows * cols
    np.testing.assert_array_equal(packed[:rows * (cols + 1)].reshape(rows, cols + 1), table.col_cdf.astype(np.float32))
    texels = packed[rows * (cols + 1):].reshape(rows, cols, 4)
    np.testing.assert_array_equal(texels[..., :3], table.image)
    np.testing.assert_array_equal(texels[..., 3], table.density.astype(np.float32))


@pytest.mark.simulator
def test_constants_refuse_a_table_too_large_for_sbuf():
    from neuron_sim.render.pathtrace.pathtrace_environment import kernel
    from neuron_sim.runtime import conv

    pixels = np.ones((1, 16384, 3), np.float32)
    table = host.table(_environment(image=_image(pixels, srgb=False), texels=16384))
    with pytest.raises(conv.CapacityError, match='texels'):
        kernel.constants(table)


@pytest.mark.simulator
@pytest.mark.parametrize('shape,rotation', [((5,), 0.), ((3, 130), 25.), ((2, 128 * 8 + 3), -70.)])
def test_kernel_sample(shape, rotation):
    from neuron_sim.render.pathtrace.pathtrace_environment import kernel

    table = _random_table(rotation=rotation, seed=len(shape))
    rng = np.random.default_rng(14)
    u = rng.random((*shape, 2)).astype(np.float32)
    valid = rng.random(shape) < 0.8
    direction, radiance, pdf = kernel.sample(table, u, valid)
    assert direction.dtype == radiance.dtype == pdf.dtype == np.float32
    expected = reference.sample(table, u, valid)
    np.testing.assert_allclose(direction, expected[0], atol=2e-4)
    np.testing.assert_allclose(radiance, expected[1], rtol=1e-6)
    np.testing.assert_allclose(pdf, expected[2], rtol=2e-3, atol=1e-6)


@pytest.mark.simulator
@pytest.mark.parametrize('rotation', [0., 40.])
def test_kernel_evaluate(rotation):
    from neuron_sim.render.pathtrace.pathtrace_environment import kernel

    table = _random_table(rotation=rotation, seed=15)
    count = 700
    direction = _uniform_directions(count, seed=16).astype(np.float32)
    valid = np.random.default_rng(17).random(count) < 0.9
    radiance, pdf = kernel.evaluate(table, direction, valid)
    assert radiance.dtype == pdf.dtype == np.float32
    expected_radiance, expected_pdf = reference.evaluate(table, direction, valid)
    same = np.all(radiance == expected_radiance, axis=-1)
    assert same.mean() > 0.99
    np.testing.assert_allclose(pdf[same], expected_pdf[same], rtol=2e-3, atol=1e-6)
    np.testing.assert_array_equal(radiance[~valid], 0.)


@pytest.mark.simulator
def test_kernel_zero_lanes_are_finite():
    from neuron_sim.render.pathtrace.pathtrace_environment import kernel

    table = _random_table(seed=18)
    valid = np.ones(4, bool)
    outputs = (*kernel.sample(table, np.zeros((4, 2), np.float32), valid),
               *kernel.evaluate(table, np.zeros((4, 3), np.float32), valid))
    for output in outputs:
        assert np.all(np.isfinite(output))


@pytest.mark.simulator
def test_kernel_rejects_float64():
    from neuron_sim.render.pathtrace.pathtrace_environment import kernel

    table = _random_table()
    with pytest.raises(TypeError):
        kernel.sample(table, np.zeros((3, 2)), np.ones(3, bool))
    with pytest.raises(TypeError):
        kernel.evaluate(table, np.zeros((3, 3)), np.ones(3, bool))
