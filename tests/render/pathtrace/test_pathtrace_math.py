"""Shared path-tracing formulas: properties of the NumPy functions, and the kernel emitters against them.

The plain tests check the NumPy functions. The simulator tests emit each formula into a small kernel, launch it
through ``runtime.conv.Kernel.simulate_batch`` and compare with the NumPy function on random float32 inputs.
"""

import math

import numpy as np
import pytest

from neuron_sim.render.pathtrace.pathtrace_light_sample import reference as light_reference
from neuron_sim.render.pathtrace.pathtrace_math import reference as pm

AXES = np.array([[1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.], [0., 0., 1.], [0., 0., -1.]])


def unit(rng, count, dtype=np.float64):
    v = rng.normal(size=(count, 3))
    return (v / np.linalg.norm(v, axis=-1, keepdims=True)).astype(dtype)


def upper(rng, count, dtype=np.float64, low=0.05):
    """Unit vectors with z >= low."""
    v = unit(rng, count)
    v[:, 2] = np.abs(v[:, 2])
    v = v[v[:, 2] >= low]
    while len(v) < count:
        v = np.concatenate([v, upper(rng, count, low=low)])
    return v[:count].astype(dtype)


def integrate(values, grid):
    """Trapezoid rule on a sorted grid."""
    return float(np.sum(0.5 * (values[1:] + values[:-1]) * np.diff(grid)))


# NumPy functions


def test_basis_orthonormal():
    rng = np.random.default_rng(0)
    normals = np.concatenate([unit(rng, 500), AXES, [[0., 0., -1. + 1e-7]], [[1e-4, 0., -np.sqrt(1 - 1e-8)]]])
    normals = normals / np.linalg.norm(normals, axis=-1, keepdims=True)
    t, b = pm.orthonormal_basis(normals)
    for first, second in ((t, t), (b, b)):
        np.testing.assert_allclose(np.sum(first * second, axis=-1), 1., atol=1e-9)
    for first, second in ((t, b), (t, normals), (b, normals)):
        np.testing.assert_allclose(np.sum(first * second, axis=-1), 0., atol=1e-9)
    np.testing.assert_allclose(np.cross(t, b), normals, atol=1e-9)


def test_basis_down_axis():
    t, b = pm.orthonormal_basis(np.array([0., 0., -1.]))
    np.testing.assert_allclose(t, [1., 0., 0.])
    np.testing.assert_allclose(b, [0., -1., 0.])


def test_frame_round_trip():
    rng = np.random.default_rng(1)
    normals = np.concatenate([unit(rng, 300), AXES])
    v = rng.normal(size=normals.shape)
    local = pm.to_local(v, normals)
    np.testing.assert_allclose(local[:, 2], np.sum(v * normals, axis=-1), atol=1e-12)
    np.testing.assert_allclose(pm.to_world(local, normals), v, atol=1e-12)
    np.testing.assert_allclose(pm.to_world(np.array([0., 0., 1.]), normals), normals, atol=1e-12)


def test_vector_helpers():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(2, 64, 3))
    np.testing.assert_allclose(pm.dot(a, b), np.sum(a * b, axis=-1))
    np.testing.assert_allclose(pm.cross(a, b), np.cross(a, b))
    np.testing.assert_allclose(np.linalg.norm(pm.normalize(a), axis=-1), 1.)
    np.testing.assert_array_equal(pm.normalize(np.zeros((4, 3))), 0.)
    np.testing.assert_allclose(pm.luminance(np.ones(3)), 1.)
    n = pm.normalize(b)
    r = pm.reflect(a, n)
    np.testing.assert_allclose(pm.dot(r, n), pm.dot(a, n))
    np.testing.assert_allclose(np.linalg.norm(r, axis=-1), np.linalg.norm(a, axis=-1))
    np.testing.assert_allclose(pm.reflect(r, n), a, atol=1e-12)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_dtype_preserved(dtype):
    rng = np.random.default_rng(3)
    v, n = unit(rng, 8, dtype), unit(rng, 8, dtype)
    u = rng.random(8).astype(dtype)
    outputs = [pm.luminance(v), pm.dot(v, n), pm.normalize(v), pm.cross(v, n), pm.reflect(v, n),
               *pm.orthonormal_basis(n), pm.to_world(v, n), pm.to_local(v, n), *pm.sincos_turn(u),
               *pm.cosine_hemisphere(u, u), pm.uniform_cone(u, u, 0.5), pm.ggx_d(u, 0.3), pm.ggx_lambda(u, 0.3),
               pm.ggx_g1(u, 0.3), pm.ggx_g2(u, u, 0.3), pm.ggx_sample_visible(np.abs(v), 0.3, u, u),
               pm.schlick(0.04, u), pm.schlick(v, u), *pm.fresnel_dielectric(u, 1.5), pm.refract(v, n, 0.7, u),
               pm.power_heuristic(u, u), pm.offset_origin(v, n, v, 1e-4)]
    for output in outputs:
        assert output.dtype == dtype


def test_zero_inputs_are_quiet():
    zero3, zero = np.zeros((2, 3)), np.zeros(2)
    with np.errstate(all='raise'):
        assert not pm.normalize(zero3).any()
        pm.orthonormal_basis(zero3)
        pm.to_world(zero3, zero3)
        pm.to_local(zero3, zero3)
        pm.cosine_hemisphere(zero, zero)
        pm.uniform_cone(zero, zero, zero)
        assert not pm.ggx_d(zero, zero).any()
        assert np.isinf(pm.ggx_lambda(zero, 0.5)).all()
        assert not pm.ggx_g1(zero, 0.5).any()
        assert not pm.ggx_g2(zero, zero, 0.5).any()
        pm.ggx_sample_visible(zero3, zero, zero, zero)
        pm.fresnel_dielectric(zero, zero)
        pm.refract(zero3, zero3, zero, zero)
        assert not pm.power_heuristic(zero, zero).any()
        pm.offset_origin(zero3, zero3, zero3, 0.)


def test_cosine_hemisphere():
    rng = np.random.default_rng(4)
    u1, u2 = rng.random((2, 200_000))
    direction, pdf = pm.cosine_hemisphere(u1, u2)
    np.testing.assert_allclose(np.linalg.norm(direction, axis=-1), 1., atol=1e-12)
    assert (direction[:, 2] >= 0).all()
    np.testing.assert_allclose(pdf, direction[:, 2] / np.pi)
    assert abs(direction[:, 2].mean() - 2 / 3) < 5e-3
    assert np.abs(direction[:, :2].mean(axis=0)).max() < 5e-3


@pytest.mark.parametrize('cos_max', [-0.5, 0., 0.7, 0.999])
def test_uniform_cone(cos_max):
    rng = np.random.default_rng(5)
    u1, u2 = rng.random((2, 50_000))
    direction = pm.uniform_cone(u1, u2, cos_max)
    np.testing.assert_allclose(np.linalg.norm(direction, axis=-1), 1., atol=1e-12)
    assert (direction[:, 2] >= cos_max - 1e-12).all()
    assert abs(direction[:, 2].mean() - (1 + cos_max) / 2) < 1e-2 * (1 - cos_max) + 1e-6


def test_sincos_turn():
    u = np.linspace(0., 1., 33)
    sine, cosine = pm.sincos_turn(u)
    np.testing.assert_allclose(sine, np.sin(2 * np.pi * u - np.pi), atol=1e-12)
    np.testing.assert_allclose(cosine, np.cos(2 * np.pi * u - np.pi), atol=1e-12)


@pytest.mark.parametrize('alpha', [0.1, 0.3, 0.7, 1.0])
def test_ggx_d_projected_area(alpha):
    """The GGX distribution integrates to 1 over the projected hemisphere: 2 pi int_0^1 D(mu) mu dmu = 1."""
    grid = 1. - np.geomspace(1e-12, 1., 400_001)[::-1]
    grid = np.unique(np.concatenate([[0.], grid, [1.]]))
    total = 2 * np.pi * integrate(pm.ggx_d(grid, alpha) * grid, grid)
    assert abs(total - 1.) < 1e-4
    assert pm.ggx_d(np.array([0., -0.5]), alpha).tolist() == [0., 0.]


@pytest.mark.parametrize('alpha', [0.1, 0.5, 1.0])
def test_ggx_masking(alpha):
    cos = np.linspace(0.01, 1., 50)
    g1 = pm.ggx_g1(cos, alpha)
    assert ((g1 > 0) & (g1 <= 1 + 1e-12)).all()
    np.testing.assert_allclose(pm.ggx_g1(np.array([1.]), alpha), 1.)
    np.testing.assert_allclose(pm.ggx_g2(cos, cos[::-1], alpha),
                               1 / (1 + pm.ggx_lambda(cos, alpha) + pm.ggx_lambda(cos[::-1], alpha)))
    np.testing.assert_allclose(pm.ggx_lambda(-cos, alpha), pm.ggx_lambda(cos, alpha))
    assert pm.ggx_g1(np.array([0.]), alpha)[0] == 0.


@pytest.mark.parametrize('alpha', [0.01, 0.2, 0.6, 1.0])
def test_ggx_sample_visible(alpha):
    rng = np.random.default_rng(6)
    wo = np.concatenate([upper(rng, 2000, low=1e-3), [[0., 0., 1.]] * 4])
    u1, u2 = rng.random((2, len(wo)))
    h = pm.ggx_sample_visible(wo, alpha, u1, u2)
    np.testing.assert_allclose(np.linalg.norm(h, axis=-1), 1., atol=1e-9)
    assert (h[:, 2] >= 0).all()
    assert (np.sum(h * wo, axis=-1) >= -1e-9).all()
    if alpha <= 0.01:
        # GGX has heavy tails, so a few half vectors lie far from the normal even at alpha = 0.01. Seen along the
        # normal, visible normals have density D(h) cos_h, whose mass beyond tan^2 = T is alpha^2 / (alpha^2 + T):
        # 0.49 % below h.z = 0.99. Oblique views weight tilted normals up by (wo . h) / cos_o, so the mixed batch
        # above sees more of them, but still only a small share.
        assert (h[:, 2] > 0.99).mean() > 0.98
        n = 200_000
        v1, v2 = rng.random((2, n))
        z = pm.ggx_sample_visible(np.array([0., 0., 1.]), alpha, v1, v2)[:, 2]
        tail = alpha ** 2 / (alpha ** 2 + (1 - 0.99 ** 2) / 0.99 ** 2)
        assert abs((z <= 0.99).mean() - tail) < 5 * math.sqrt(tail * (1 - tail) / n)


def test_ggx_visible_normal_mean():
    """Viewed along the normal, visible normals have density D(h) cos_h, so their mean cosine is
    int D(mu) mu^2 dmu / int D(mu) mu dmu."""
    alpha = 0.5
    rng = np.random.default_rng(7)
    u1, u2 = rng.random((2, 200_000))
    h = pm.ggx_sample_visible(np.array([0., 0., 1.]), alpha, u1, u2)
    grid = np.linspace(0., 1., 200_001)
    expected = integrate(pm.ggx_d(grid, alpha) * grid ** 2, grid) / integrate(pm.ggx_d(grid, alpha) * grid, grid)
    assert abs(h[:, 2].mean() - expected) < 3e-3


def test_schlick():
    c = np.array([0., 0.5, 1.])
    np.testing.assert_allclose(pm.schlick(0.04, c), 0.04 + 0.96 * (1 - c) ** 5)
    rgb = pm.schlick(np.array([[0.9, 0.5, 0.1]] * 3), c)
    assert rgb.shape == (3, 3)
    np.testing.assert_allclose(rgb[2], [0.9, 0.5, 0.1])
    np.testing.assert_allclose(rgb[0], 1.)


@pytest.mark.parametrize('eta', [1 / 1.5, 1 / 1.33, 1.33, 1.5, 2.4])
def test_fresnel_normal_incidence(eta):
    reflectance, cos_t = pm.fresnel_dielectric(np.array([1.]), eta)
    np.testing.assert_allclose(reflectance, ((eta - 1) / (eta + 1)) ** 2)
    np.testing.assert_allclose(cos_t, 1.)


def test_fresnel_limits():
    cos = np.linspace(0., 1., 101)
    # eta = 1 away from grazing: no reflection, the ray goes straight through.
    reflectance, cos_t = pm.fresnel_dielectric(cos[1:], 1.)
    np.testing.assert_allclose(reflectance, 0., atol=1e-12)
    np.testing.assert_allclose(cos_t, cos[1:], atol=1e-12)
    # eta = 1 at exactly grazing incidence: s2 = 1, which the documented rule counts as total reflection.
    reflectance, cos_t = pm.fresnel_dielectric(np.array([0.]), 1.)
    np.testing.assert_array_equal(reflectance, 1.)
    np.testing.assert_array_equal(cos_t, 0.)
    critical = np.sqrt(1 - 1 / 1.5 ** 2)
    reflectance, cos_t = pm.fresnel_dielectric(cos, 1.5)
    inside = cos < critical - 1e-9
    np.testing.assert_array_equal(reflectance[inside], 1.)
    np.testing.assert_array_equal(cos_t[inside], 0.)
    assert ((reflectance >= 0) & (reflectance <= 1)).all()
    reflectance, _ = pm.fresnel_dielectric(np.array([0.]), 1 / 1.5)
    np.testing.assert_allclose(reflectance, 1.)


def test_refract_snell():
    rng = np.random.default_rng(8)
    normal = np.array([0., 0., 1.])
    w = upper(rng, 1000, low=1e-3)
    eta = rng.uniform(0.5, 2., len(w))
    reflectance, cos_t = pm.fresnel_dielectric(w[:, 2], eta)
    passing = reflectance < 1
    t = pm.refract(w, normal, eta, cos_t)
    t, w, eta, cos_t = t[passing], w[passing], eta[passing], cos_t[passing]
    np.testing.assert_allclose(np.linalg.norm(t, axis=-1), 1., atol=1e-9)
    np.testing.assert_allclose(t[:, 2], -cos_t, atol=1e-12)
    sin_i = np.linalg.norm(w[:, :2], axis=-1)
    sin_t = np.linalg.norm(t[:, :2], axis=-1)
    np.testing.assert_allclose(sin_t, eta * sin_i, atol=1e-9)
    np.testing.assert_allclose(t[:, :2], -eta[:, None] * w[:, :2], atol=1e-12)


def test_power_heuristic():
    a = np.array([0., 1., 0., 1., 3.])
    b = np.array([0., 0., 2., 1., 4.])
    np.testing.assert_allclose(pm.power_heuristic(a, b), [0., 1., 0., 0.5, 9 / 25])
    both = pm.power_heuristic(a[1:], b[1:]) + pm.power_heuristic(b[1:], a[1:])
    np.testing.assert_allclose(both, 1.)


def test_offset_origin_side():
    p = np.zeros((3, 3))
    n = np.array([[0., 0., 1.]] * 3)
    w = np.array([[0., 0., 1.], [0., 0., -1.], [1., 0., 0.]])
    np.testing.assert_allclose(pm.offset_origin(p, n, w, 0.1), [[0., 0., .1], [0., 0., -.1], [0., 0., .1]])


# Kernel emitters against the NumPy functions (NKI simulator)

LANES = 4


def _flatten(value):
    if isinstance(value, tuple):
        return [tile for part in value for tile in _flatten(part)]
    return [value]


def simulate(emit, inputs):
    """Emit ``emit(work, *tiles)`` into one kernel, launch it once and return its outputs as ``(128, LANES)`` arrays.

    ``inputs`` are float32 arrays of shape ``(128, LANES)``; each becomes a ``(1, LANES)`` tile.
    """
    program, data, count = build(emit, inputs)
    result = program.simulate_batch(data)
    return unpack(result[0] if isinstance(result, tuple) else result, count)


def unpack(result, count):
    """The ``count`` outputs of a ``build`` kernel's result as ``(128, LANES)`` arrays."""
    result = np.asarray(result).reshape(128, count, LANES)
    return [result[:, row, :] for row in range(count)]


def build(emit, inputs):
    """``(kernel, data, output count)`` of ``emit(work, *tiles)`` on ``inputs``, as ``simulate`` launches it."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.render.pathtrace.pathtrace_math import kernel as math_kernel
    from neuron_sim.runtime import conv

    cx = conv.Context(1)
    source = cx.temp(len(inputs), LANES)
    tiles = [source.rows(row, 1) for row in range(len(inputs))]
    work = math_kernel.PathWork(cx)
    results = _flatten(emit(work, *tiles))
    output = cx.temp(len(results), LANES)
    for row, tile in enumerate(results):
        cx.issue('copy', output.rows(row, 1), tile)
    work.finish()
    shapes, ops, slot = tuple(cx.shapes), tuple(cx.ops), output.slot
    cx.instructions['DMA'] += 2

    @nki.jit
    def function(data):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=data)
        math_kernel.execute_ops(slots, ops)
        result = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[slot])
        return result

    program = conv.Kernel('pathtrace_math_test', ('data',), ('result',), 1, cx.instructions, cx.peak, function,
                          (shapes[0],))
    data = np.stack([np.asarray(value, np.float32) for value in inputs], axis=1).reshape(shapes[0])
    return program, data, len(results)


def _vec(values, start):
    return tuple(values[start:start + 3])


def _split(array):
    """``(..., 3)`` -> list of three ``(...)`` arrays."""
    return [array[..., axis] for axis in range(3)]


def _flat_reference(value):
    if isinstance(value, tuple):
        return [array for part in value for array in _flat_reference(part)]
    value = np.asarray(value)
    return _split(value) if value.ndim == 3 else [value]


def _random(seed):
    rng = np.random.default_rng(seed)
    shape = (128, LANES)

    def uniform(low=0., high=1.):
        return rng.uniform(low, high, shape).astype(np.float32)

    def unit3(hemisphere=False, low=0.05):
        v = rng.normal(size=(*shape, 3))
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        if hemisphere:
            v[..., 2] = np.maximum(np.abs(v[..., 2]), low)
            v /= np.linalg.norm(v, axis=-1, keepdims=True)
        return v.astype(np.float32)

    def normal3(scale=1.):
        return (scale * rng.normal(size=(*shape, 3))).astype(np.float32)

    return uniform, unit3, normal3


def _cases():
    """name -> (inputs, emitter, reference) with inputs a list of float32 (128, LANES) arrays."""
    from neuron_sim.render.pathtrace.pathtrace_math import kernel as k

    uniform, unit3, normal3 = _random(11)
    a, b = normal3(), normal3()
    n, n2 = unit3(), unit3()
    v = normal3()
    rgb = uniform(0., 2.), uniform(0., 2.), uniform(0., 2.)
    u1, u2, cos_max = uniform(), uniform(), uniform(-0.9, 0.99)
    wo = unit3(hemisphere=True)
    alpha = uniform(0.05, 1.)
    cos_h, cos_o, cos_i = uniform(0.05, 1.), uniform(-1., 1.), uniform(0.05, 1.)
    cos_o = np.where(np.abs(cos_o) < 0.05, 0.5, cos_o).astype(np.float32)
    f0 = uniform(0., 1.)
    eta = uniform(0.5, 2.)
    cos_f = uniform(0., 1.)
    s2 = eta.astype(np.float64) ** 2 * (1 - cos_f.astype(np.float64) ** 2)
    cos_f = np.where(np.abs(s2 - 1) < 0.02, 1., cos_f).astype(np.float32)
    pdf_a, pdf_b = uniform(0., 5.), uniform(0., 5.)
    pdf_a[:, 0], pdf_b[:, 0] = 0., 0.
    p = normal3(10.)
    eps = uniform(1e-4, 1e-2)
    w_side = unit3()

    def stack(*parts):
        return np.stack(parts, axis=-1)

    def split(*arrays):
        return [part for array in arrays for part in (_split(array) if array.ndim == 3 else [array])]

    rgb3 = stack(*rgb)
    w_up = unit3(hemisphere=True, low=0.05)
    _, cos_t = pm.fresnel_dielectric(w_up[..., 2], eta)
    return {
        'luminance': (list(rgb), lambda w, *t: k.emit_luminance(w, _vec(t, 0)), lambda: pm.luminance(rgb3)),
        'dot': (split(a, b), lambda w, *t: k.emit_dot(w, _vec(t, 0), _vec(t, 3)), lambda: pm.dot(a, b)),
        'normalize': (split(a), lambda w, *t: k.emit_normalize(w, _vec(t, 0)), lambda: pm.normalize(a)),
        'cross': (split(a, b), lambda w, *t: k.emit_cross(w, _vec(t, 0), _vec(t, 3)), lambda: pm.cross(a, b)),
        'reflect': (split(a, n), lambda w, *t: k.emit_reflect(w, _vec(t, 0), _vec(t, 3)), lambda: pm.reflect(a, n)),
        'basis': (split(n), lambda w, *t: k.emit_basis(w, _vec(t, 0)), lambda: pm.orthonormal_basis(n)),
        'to_world': (split(v, n2), lambda w, *t: k.emit_to_world(w, _vec(t, 0), _vec(t, 3)),
                     lambda: pm.to_world(v, n2)),
        'to_local': (split(v, n2), lambda w, *t: k.emit_to_local(w, _vec(t, 0), _vec(t, 3)),
                     lambda: pm.to_local(v, n2)),
        'sincos_turn': ([u1], lambda w, t: k.emit_sincos_turn(w, t), lambda: pm.sincos_turn(u1)),
        'cosine_hemisphere': ([u1, u2], lambda w, x, y: k.emit_cosine_hemisphere(w, x, y),
                              lambda: pm.cosine_hemisphere(u1, u2)),
        'uniform_cone': ([u1, u2, cos_max], lambda w, x, y, z: k.emit_uniform_cone(w, x, y, z),
                         lambda: pm.uniform_cone(u1, u2, cos_max)),
        'uniform_cone_number': ([u1, u2], lambda w, x, y: k.emit_uniform_cone(w, x, y, 0.25),
                                lambda: pm.uniform_cone(u1, u2, np.float32(0.25))),
        'ggx_d': ([cos_h, alpha], lambda w, x, y: k.emit_ggx_d(w, x, y), lambda: pm.ggx_d(cos_h, alpha)),
        'ggx_lambda': ([cos_o, alpha], lambda w, x, y: k.emit_ggx_lambda(w, x, y),
                       lambda: pm.ggx_lambda(cos_o, alpha)),
        'ggx_g1': ([cos_o, alpha], lambda w, x, y: k.emit_ggx_g1(w, x, y), lambda: pm.ggx_g1(cos_o, alpha)),
        'ggx_g2': ([cos_o, cos_i, alpha], lambda w, x, y, z: k.emit_ggx_g2(w, x, y, z),
                   lambda: pm.ggx_g2(cos_o, cos_i, alpha)),
        'ggx_sample_visible': ([*split(wo), alpha, u1, u2],
                               lambda w, *t: k.emit_ggx_sample_visible(w, _vec(t, 0), t[3], t[4], t[5]),
                               lambda: pm.ggx_sample_visible(wo, alpha, u1, u2)),
        'schlick': ([f0, cos_i], lambda w, x, y: k.emit_schlick(w, x, y), lambda: pm.schlick(f0, cos_i)),
        'schlick_rgb': ([*rgb, cos_i], lambda w, *t: k.emit_schlick(w, _vec(t, 0), t[3]),
                        lambda: pm.schlick(rgb3, cos_i)),
        'fresnel_dielectric': ([cos_f, eta], lambda w, x, y: k.emit_fresnel_dielectric(w, x, y),
                               lambda: pm.fresnel_dielectric(cos_f, eta)),
        'refract': ([*split(w_up), eta, cos_t.astype(np.float32)],
                    lambda w, *t: k.emit_refract(w, _vec(t, 0), _normal_up(w, t[0]), t[3], t[4]),
                    lambda: pm.refract(w_up, np.array([0., 0., 1.], np.float32), eta, cos_t)),
        'power_heuristic': ([pdf_a, pdf_b], lambda w, x, y: k.emit_power_heuristic(w, x, y),
                            lambda: pm.power_heuristic(pdf_a, pdf_b)),
        'offset_origin': (split(p, n, w_side) + [eps],
                          lambda w, *t: k.emit_offset_origin(w, _vec(t, 0), _vec(t, 3), _vec(t, 6), t[9]),
                          lambda: pm.offset_origin(p, n, w_side, eps)),
        'offset_origin_number': (split(p, n, w_side),
                                 lambda w, *t: k.emit_offset_origin(w, _vec(t, 0), _vec(t, 3), _vec(t, 6), 1e-3),
                                 lambda: pm.offset_origin(p, n, w_side, np.float32(1e-3))),
    }


def _normal_up(work, like):
    """The constant normal (0, 0, 1) as a 3-tuple of tiles."""
    return work.const(like, 0.), work.const(like, 0.), work.const(like, 1.)


CASES = ('luminance', 'dot', 'normalize', 'cross', 'reflect', 'basis', 'to_world', 'to_local', 'sincos_turn',
         'cosine_hemisphere', 'uniform_cone', 'uniform_cone_number', 'ggx_d', 'ggx_lambda', 'ggx_g1', 'ggx_g2',
         'ggx_sample_visible', 'schlick', 'schlick_rgb', 'fresnel_dielectric', 'refract', 'power_heuristic',
         'offset_origin', 'offset_origin_number')


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
def test_emitter_matches_reference(name):
    inputs, emit, reference = _cases()[name]
    got = simulate(emit, inputs)
    expected = _flat_reference(reference())
    assert len(got) == len(expected)
    for actual, wanted in zip(got, expected, strict=True):
        wanted = np.broadcast_to(np.asarray(wanted, np.float32), actual.shape)
        np.testing.assert_allclose(actual, wanted, rtol=1e-3, atol=1e-4, err_msg=name)


@pytest.mark.simulator
def test_emitter_edges():
    """Zero vectors, zero pdfs, grazing cosines and total internal reflection on the kernel side."""
    from neuron_sim.render.pathtrace.pathtrace_math import kernel as k

    zero = np.zeros((128, LANES), np.float32)
    cos = np.tile(np.array([0., 1e-3, 1., 0.1], np.float32), (128, 1))

    def emit(work, x, c):
        return (k.emit_normalize(work, (x, x, x)), k.emit_power_heuristic(work, x, x),
                k.emit_ggx_g1(work, c, 0.5), k.emit_fresnel_dielectric(work, c, 1.5), work.sqrt(x),
                work.sqrt(work.op('offset', x, -1.)), work.clip(c, 0.05, 0.5))

    got = simulate(emit, [zero, cos])
    np.testing.assert_array_equal(np.stack(got[:4]), 0.)
    expected_g1 = pm.ggx_g1(cos, np.float32(0.5))
    np.testing.assert_allclose(got[4], expected_g1, rtol=1e-3, atol=1e-6)
    expected_f, expected_t = pm.fresnel_dielectric(cos, np.float32(1.5))
    np.testing.assert_allclose(got[5], expected_f, rtol=1e-3, atol=1e-6)
    np.testing.assert_allclose(got[6], expected_t, rtol=1e-3, atol=1e-6)
    np.testing.assert_array_equal(got[7], 0.)
    np.testing.assert_array_equal(got[8], 0.)
    np.testing.assert_allclose(got[9], np.clip(cos, 0.05, 0.5))


# Every comparison with NaN is false: the reference's ``x > 0`` masks are 0 on NaN lanes, and so are the kernels'.
POSITIVE_MODULES = ('pathtrace_math', 'pathtrace_environment', 'pathtrace_surface', 'pathtrace_bsdf',
                    'pathtrace_light_sample')


def nan_inputs():
    """Two ``(128, LANES)`` float32 inputs that hold NaN, signed zeros, infinities and a subnormal-range value."""
    first = np.tile(np.array([np.nan, -1., 0., 1e-30], np.float32), (128, LANES // 4))
    second = np.tile(np.array([np.inf, np.nan, -np.inf, -0.], np.float32), (128, LANES // 4))
    return [first, second]


def nan_emit(work, x, y):
    """Each module's ``_positive`` on both inputs, ``sqrt`` (after the engine's ``max(x, 0)``) and masked emitters.

    Last come the light sampler's ``r2 > radius2`` cone mask both ways and its ``v . v > 0`` direction guard.
    """
    import importlib

    from neuron_sim.render.pathtrace.pathtrace_light_sample import kernel as light
    from neuron_sim.render.pathtrace.pathtrace_math import kernel as k

    masks = []
    for name in POSITIVE_MODULES:
        module = importlib.import_module(f'neuron_sim.render.pathtrace.{name}.kernel')
        masks += [module._positive(work, x), module._positive(work, y)]
    clipped = work.maximum(x, 0.), work.maximum(y, 0.)
    return (*masks, *clipped, *(work.sqrt(value) for value in clipped), k.emit_power_heuristic(work, x, y),
            k.emit_power_heuristic(work, y, x), k.emit_normalize(work, (x, y, x)),
            light._cone(work, x, y)[0], light._cone(work, y, x)[0], light._unit_or_up(work, (x, y, x)))


def nan_expected(x, y, clipped):
    """What ``nan_emit`` gives, from the NumPy reference; ``clipped`` is the engine's ``max(x, 0), max(y, 0)``.

    NaN through ``max`` is the engine's (``np.maximum`` keeps it, the NKI simulator gives 0), so ``sqrt`` is checked
    against ``np.sqrt`` of what the engine's ``max`` returned; ``clipped`` itself is checked off the NaN lanes.
    """
    with np.errstate(invalid='ignore'):
        masks = [(x > 0).astype(np.float32), (y > 0).astype(np.float32)] * len(POSITIVE_MODULES)
        bounds = [np.where(np.isnan(value), engine, np.maximum(value, 0.))
                  for value, engine in zip((x, y), clipped, strict=True)]
        normal = _split(pm.normalize(np.stack([x, y, x], axis=-1)))
        cones = (light_reference._cone(x, y)[0], light_reference._cone(y, x)[0])
        up = _split(light_reference._unit_or_up(np.stack([x, y, x], axis=-1)))
        return (*masks, *bounds, *(np.sqrt(value) for value in clipped), pm.power_heuristic(x, y),
                pm.power_heuristic(y, x), *normal, *(cone.astype(np.float32) for cone in cones), *up)


def check_nan(got, inputs):
    """``got`` (the outputs of ``nan_emit``) equals ``nan_expected``, NaN lanes included."""
    count = 2 * len(POSITIVE_MODULES)
    expected = nan_expected(*inputs, got[count:count + 2])
    assert len(got) == len(expected)
    for index, (actual, wanted) in enumerate(zip(got, expected, strict=True)):
        np.testing.assert_array_equal(actual, np.asarray(wanted, np.float32), err_msg=str(index))


@pytest.mark.simulator
def test_emitter_nan_matches_reference():
    """``_positive`` of all five modules is 0 for NaN (the reference's ``x > 0``), and so are the masks built on it."""
    inputs = nan_inputs()
    check_nan(simulate(nan_emit, inputs), inputs)


@pytest.mark.simulator
def test_log_exp():
    rng = np.random.default_rng(12)
    x = rng.uniform(0.01, 10., (128, LANES)).astype(np.float32)
    y = rng.uniform(-5., 5., (128, LANES)).astype(np.float32)
    z = rng.uniform(-5., 5., (128, LANES)).astype(np.float32)
    got = simulate(lambda work, a, b, c: (work.log(a), work.exp(b), work.div(b, a), work.minimum(b, c),
                                          work.maximum(b, c), work.sqrt(a)), [x, y, z])
    expected = (np.log(x), np.exp(y), y / x, np.minimum(y, z), np.maximum(y, z), np.sqrt(x))
    for actual, wanted in zip(got, expected, strict=True):
        np.testing.assert_allclose(actual, wanted, rtol=1e-3, atol=1e-5)


@pytest.mark.simulator
def test_path_work_rejects_bad_vectors():
    from neuron_sim.render.pathtrace.pathtrace_math import kernel as k
    from neuron_sim.runtime import conv

    cx = conv.Context(1)
    work = k.PathWork(cx)
    x = cx.temp(1, 2)
    with pytest.raises(TypeError):
        k.emit_dot(work, (x, x), (x, x, x))
    with pytest.raises(ValueError):
        k.emit_dot(work, (x, x, cx.temp(1, 3)), (x, x, x))
    with pytest.raises(TypeError):
        k.emit_uniform_cone(work, x, x, 'wide')


# Tangent frames and normal perturbation (normal maps)


def test_tangent_frame_orthonormal():
    """``(t', b, n)`` is a right-handed orthonormal frame and ``t'`` keeps the side of the given tangent."""
    rng = np.random.default_rng(21)
    normals = np.concatenate([unit(rng, 400), AXES])
    tangents = rng.normal(size=normals.shape)
    tangent, bitangent = pm.tangent_frame(normals, tangents)
    for first, second in ((tangent, tangent), (bitangent, bitangent)):
        np.testing.assert_allclose(np.sum(first * second, axis=-1), 1., atol=1e-9)
    for first, second in ((tangent, bitangent), (tangent, normals), (bitangent, normals)):
        np.testing.assert_allclose(np.sum(first * second, axis=-1), 0., atol=1e-9)
    np.testing.assert_allclose(np.cross(tangent, bitangent), normals, atol=1e-9)
    assert (np.sum(tangent * tangents, axis=-1) > 0).all()


def test_tangent_frame_zero_and_parallel_tangents():
    normals = np.array([[0., 0., 1.], [0., 1., 0.]])
    tangent, bitangent = pm.tangent_frame(normals, np.array([[0., 0., 0.], [0., 2., 0.]]))
    np.testing.assert_array_equal(tangent, 0.)
    np.testing.assert_array_equal(bitangent, 0.)


def test_perturb_identity():
    """The tangent-space normal (0, 0, 1) leaves the normal; a zero tangent or a zero vector leaves it too."""
    rng = np.random.default_rng(22)
    normals = unit(rng, 200)
    tangents = rng.normal(size=normals.shape)
    np.testing.assert_allclose(pm.perturb_normal(normals, tangents, np.array([0., 0., 1.])), normals, atol=1e-12)
    local = rng.normal(size=normals.shape)
    np.testing.assert_array_equal(pm.perturb_normal(normals, np.zeros(3), local), normals)
    np.testing.assert_array_equal(pm.perturb_normal(normals, tangents, np.zeros(3)), normals)


def test_perturb_tilts_in_the_tangent_frame():
    n, t = np.array([0., 0., 1.]), np.array([1., 0., .3])
    np.testing.assert_allclose(pm.perturb_normal(n, t, np.array([1., 0., 1.])), np.array([1., 0., 1.]) / np.sqrt(2),
                               atol=1e-12)
    np.testing.assert_allclose(pm.perturb_normal(n, t, np.array([0., 1., 0.])), [0., 1., 0.], atol=1e-12)
    rng = np.random.default_rng(23)
    normals, local = unit(rng, 100), rng.normal(size=(100, 3))
    mapped = pm.perturb_normal(normals, rng.normal(size=(100, 3)), local)
    np.testing.assert_allclose(np.linalg.norm(mapped, axis=-1), 1., atol=1e-12)


def test_perturb_keeps_float32():
    n = np.array([[0., 0., 1.]], np.float32)
    t = np.array([[1., 0., 0.]], np.float32)
    assert pm.perturb_normal(n, t, np.array([[.2, .1, 1.]], np.float32)).dtype == np.float32
    assert all(part.dtype == np.float32 for part in pm.tangent_frame(n, t))


@pytest.mark.simulator
def test_tangent_emitters_match_reference():
    """``emit_tangent_frame`` and ``emit_perturb_normal`` against the NumPy functions, zero tangents included."""
    from neuron_sim.render.pathtrace.pathtrace_math import kernel as k

    uniform, unit3, normal3 = _random(24)
    n = unit3()
    t = normal3()
    t[:, 0] = 0.
    t[:, 1] = n[:, 1]
    local = np.stack([uniform(-1., 1.), uniform(-1., 1.), uniform(.2, 1.)], axis=-1)
    local[:, 2, :] = 0.
    inputs = [*_split(n), *_split(t), *_split(local)]
    got = simulate(lambda w, *tiles: (k.emit_tangent_frame(w, _vec(tiles, 0), _vec(tiles, 3)),
                                      k.emit_perturb_normal(w, _vec(tiles, 0), _vec(tiles, 3), _vec(tiles, 6))),
                   inputs)
    tangent, bitangent = pm.tangent_frame(n, t)
    expected = [*_split(tangent), *_split(bitangent), *_split(pm.perturb_normal(n, t, local))]
    assert len(got) == len(expected)
    for actual, wanted in zip(got, expected, strict=True):
        np.testing.assert_allclose(actual, wanted, rtol=1e-3, atol=1e-4)
