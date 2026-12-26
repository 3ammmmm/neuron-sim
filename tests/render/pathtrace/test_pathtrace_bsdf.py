"""Surface scattering of the path tracer: properties of the NumPy reference, and the kernels against it.

The plain tests check the reference: shapes and dtypes, invalid lanes, argument checks, reciprocity, two-sided
reflection, energy (white diffuse, metal, glass, the default dielectric at every angle), the diffuse weight under
the specular layer, agreement of two albedo estimators, the sampled pdf, Fresnel choice and Snell's law on glass.
Rough glass (``transmission_roughness > 0``): white furnace, reciprocity with the eta^2 factor, sample and
evaluate pdf agreement, the pdf integral, the smooth limit, and a zero glass roughness that gives the smooth glass
results bit for bit (against a copy of the smooth-glass formulas kept in this file).
The simulator tests launch the kernels through ``Kernel.simulate_batch`` and compare them with the reference on
random float32 batches.
"""

from math import pi

import numpy as np
import pytest

from neuron_sim.render.pathtrace.pathtrace_bsdf import reference as bsdf
from neuron_sim.render.pathtrace.pathtrace_bsdf.static import ALPHA_MIN, EVALUATE, SAMPLE, BsdfSample, BsdfValue
from neuron_sim.render.pathtrace.pathtrace_math import reference as pm
from neuron_sim.render.pathtrace.pathtrace_scene.static import MATERIAL

UP = np.array([0., 0., 1.])


def material(count, base=(1., 1., 1.), metallic=0., roughness=0.5, specular=0.5, transmission=0., ior=1.5,
             transmission_roughness=0., dtype=np.float64):
    """``(1, count, 9)`` rows of one material."""
    row = np.array([*base, metallic, roughness, specular, transmission, ior, transmission_roughness], dtype)
    return np.ascontiguousarray(np.broadcast_to(row, (1, count, len(MATERIAL))))


def lanes(vector, count, dtype=np.float64):
    """One vector repeated over ``(1, count)`` lanes."""
    return np.ascontiguousarray(np.broadcast_to(np.asarray(vector, dtype), (1, count, 3)))


def polar(theta, phi=0.):
    """Unit vector at angle ``theta`` from +z and azimuth ``phi``."""
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


def unit(rng, shape):
    v = rng.normal(size=(*shape, 3))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def toward(rng, normal, low=0.05):
    """Unit vectors on the side of ``normal`` with ``dot >= low``, one per normal."""
    v = unit(rng, normal.shape[:-1])
    cos = np.sum(v * normal, axis=-1)
    v = np.where((cos < 0)[..., None], v - 2 * cos[..., None] * normal, v)
    cos = np.abs(cos)
    lift = np.maximum(low - cos, 0.)[..., None]
    v = v + lift * normal
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def valid(count):
    return np.ones((1, count), bool)


def random_materials(rng, shape, transmission=True, roughness=(0., 1.), glass_roughness=None):
    """Random material rows: metallic and transmission are often exactly 0 or 1.

    ``glass_roughness`` is None (smooth glass, a transmission roughness of 0) or a ``(low, high)`` range.
    """
    base = rng.random((*shape, 3))
    metallic = rng.choice([0., 1., 0.5], size=shape) * np.where(rng.random(shape) < 0.5, 1., rng.random(shape))
    trans = rng.choice([0., 1.], size=shape) * np.where(rng.random(shape) < 0.5, 1., rng.random(shape))
    if not transmission:
        trans = np.zeros(shape)
    rough = rng.uniform(*roughness, size=shape)
    specular = rng.random(shape)
    ior = rng.uniform(1.1, 2.4, size=shape)
    glass = np.zeros(shape) if glass_roughness is None else rng.uniform(*glass_roughness, size=shape)
    return np.concatenate([base, np.stack([metallic, rough, specular, trans, ior, glass], axis=-1)], axis=-1)


# Static


def test_static_declarations():
    assert EVALUATE.reads == ('material', 'normal', 'wo', 'wi')
    assert EVALUATE.writes == ('value', 'pdf')
    assert SAMPLE.reads == ('material', 'normal', 'wo', 'u')
    assert SAMPLE.writes == ('wi', 'weight', 'pdf', 'delta', 'transmit')
    assert BsdfValue._fields == EVALUATE.writes
    assert BsdfSample._fields == SAMPLE.writes
    assert ALPHA_MIN == 0.01


# Reference: shapes, masks, arguments


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shapes_and_dtypes(dtype):
    rng = np.random.default_rng(0)
    shape = (2, 5)
    rows = random_materials(rng, shape).astype(dtype)
    normal = unit(rng, shape).astype(dtype)
    wo, wi = toward(rng, normal).astype(dtype), toward(rng, normal).astype(dtype)
    u = rng.random((*shape, 4)).astype(dtype)
    mask = np.ones(shape, bool)
    value = bsdf.evaluate(rows, normal, wo, wi, mask)
    assert isinstance(value, BsdfValue)
    assert value.value.shape == (*shape, 3) and value.pdf.shape == shape
    assert value.value.dtype == dtype and value.pdf.dtype == dtype
    drawn = bsdf.sample(rows, normal, wo, u, mask)
    assert isinstance(drawn, BsdfSample)
    assert drawn.wi.shape == (*shape, 3) and drawn.weight.shape == (*shape, 3) and drawn.pdf.shape == shape
    assert drawn.wi.dtype == dtype and drawn.weight.dtype == dtype and drawn.pdf.dtype == dtype
    assert drawn.delta.dtype == np.bool_ and drawn.transmit.dtype == np.bool_
    for array in (*value, *drawn):
        assert np.all(np.isfinite(array))


def test_mixed_precision_widens():
    rows = material(3)
    normal, wo = lanes(UP, 3), lanes(polar(0.4), 3)
    u = np.full((1, 3, 4), 0.25, np.float32)
    assert bsdf.sample(rows, normal, wo, u, valid(3)).weight.dtype == np.float64


def test_invalid_lanes_are_zero():
    rng = np.random.default_rng(1)
    shape = (3, 40)
    rows = random_materials(rng, shape)
    normal = unit(rng, shape)
    wo, wi = toward(rng, normal), toward(rng, normal)
    u = rng.random((*shape, 4))
    mask = rng.random(shape) < 0.5
    value = bsdf.evaluate(rows, normal, wo, wi, mask)
    drawn = bsdf.sample(rows, normal, wo, u, mask)
    for array in (*value, *drawn):
        assert not np.any(array[~mask])
    assert np.any(drawn.weight[mask])


def test_rejects_bad_arguments():
    rows, normal, wo = material(2), lanes(UP, 2), lanes(polar(0.3), 2)
    u = np.full((1, 2, 4), 0.5)
    with pytest.raises(TypeError):
        bsdf.sample(rows, normal, wo, u, np.ones((1, 2), np.int32))
    with pytest.raises(ValueError):
        bsdf.sample(rows, normal, wo, u, np.ones(2, bool))
    with pytest.raises(ValueError):
        bsdf.sample(rows[..., :8], normal, wo, u, valid(2))
    with pytest.raises(ValueError):
        bsdf.sample(rows, normal, wo, u[..., :3], valid(2))
    with pytest.raises(ValueError):
        bsdf.evaluate(rows, normal, wo, wo[:, :1], valid(2))
    with pytest.raises(TypeError):
        bsdf.evaluate(rows, normal.astype(np.int64), wo, wo, valid(2))
    with pytest.raises(TypeError):
        bsdf.evaluate(rows.astype(np.float16), normal, wo, wo, valid(2))


def test_black_surface_and_grazing_view_scatter_nothing():
    count = 64
    rng = np.random.default_rng(2)
    u = rng.random((1, count, 4))
    black = material(count, base=(0., 0., 0.), specular=0.)
    drawn = bsdf.sample(black, lanes(UP, count), lanes(polar(0.5), count), u, valid(count))
    for array in drawn:
        assert not np.any(array)
    assert not np.any(bsdf.evaluate(black, lanes(UP, count), lanes(polar(0.5), count),
                                    lanes(polar(0.7, 2.), count), valid(count)).value)
    flat = bsdf.sample(material(count), lanes(UP, count), lanes([1., 0., 0.], count), u, valid(count))
    for array in flat:
        assert not np.any(array)


# Reference: reflection lobes


def test_evaluate_is_reciprocal():
    """Without the specular layer every lobe is reciprocal; the layer's diffuse weight depends on ``wo`` only."""
    rng = np.random.default_rng(3)
    shape = (1, 2000)
    rows = random_materials(rng, shape)
    rows[..., 5] = 0.
    normal = unit(rng, shape)
    wo, wi = toward(rng, normal, 0.02), toward(rng, normal, 0.02)
    forward = bsdf.evaluate(rows, normal, wo, wi, valid(shape[1]))
    backward = bsdf.evaluate(rows, normal, wi, wo, valid(shape[1]))
    cos_o, cos_i = pm.dot(normal, wo), pm.dot(normal, wi)
    np.testing.assert_allclose(forward.value / cos_i[..., None], backward.value / cos_o[..., None],
                               rtol=1e-9, atol=1e-12)
    assert np.all(forward.value >= 0) and np.any(forward.value > 0)


def test_reflection_is_two_sided():
    rng = np.random.default_rng(4)
    shape = (1, 500)
    rows = random_materials(rng, shape, transmission=False)
    normal = unit(rng, shape)
    wo, wi = toward(rng, normal), toward(rng, normal)
    u = rng.random((*shape, 4))
    front = bsdf.evaluate(rows, normal, wo, wi, valid(shape[1]))
    back = bsdf.evaluate(rows, -normal, wo, wi, valid(shape[1]))
    for first, second in zip(front, back, strict=True):
        np.testing.assert_array_equal(first, second)
    drawn, flipped = bsdf.sample(rows, normal, wo, u, valid(shape[1])), bsdf.sample(rows, -normal, wo, u,
                                                                                     valid(shape[1]))
    for first, second in zip(drawn, flipped, strict=True):
        np.testing.assert_array_equal(first, second)


def test_no_reflection_through_the_surface():
    rng = np.random.default_rng(5)
    shape = (1, 300)
    rows = random_materials(rng, shape)
    normal = unit(rng, shape)
    wo, wi = toward(rng, normal), toward(rng, -normal)
    value = bsdf.evaluate(rows, normal, wo, wi, valid(shape[1]))
    assert not np.any(value.value) and not np.any(value.pdf)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_white_diffuse_weight_is_one(dtype):
    rng = np.random.default_rng(6)
    count = 4000
    rows = material(count, specular=0., roughness=0.7, dtype=dtype)
    normal = unit(rng, (1, count))
    wo = toward(rng, normal).astype(dtype)
    normal = normal.astype(dtype)
    u = rng.random((1, count, 4)).astype(dtype)
    drawn = bsdf.sample(rows, normal, wo, u, valid(count))
    np.testing.assert_allclose(drawn.weight, 1., rtol=1e-6)
    cos_i = pm.dot(normal, drawn.wi)
    assert np.all(cos_i > 0) and not np.any(drawn.delta) and not np.any(drawn.transmit)
    np.testing.assert_allclose(drawn.pdf, cos_i / pi, rtol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(drawn.wi, axis=-1), 1., rtol=1e-5)
    value = bsdf.evaluate(rows, normal, wo, drawn.wi, valid(count))
    np.testing.assert_allclose(value.value, np.repeat(value.pdf[..., None], 3, axis=-1), rtol=1e-6)


@pytest.mark.parametrize('theta', [0., 0.5, 1.0])
def test_metal_albedo(theta):
    """Base colour 1, roughness 0.5: every sample weight is G2 / G1 <= 1 and the albedo stays above 0.8."""
    rng = np.random.default_rng(7)
    count = 20000
    rows = material(count, metallic=1., roughness=0.5)
    drawn = bsdf.sample(rows, lanes(UP, count), lanes(polar(theta), count), rng.random((1, count, 4)), valid(count))
    assert np.all(drawn.weight <= 1. + 1e-9)
    np.testing.assert_array_equal(drawn.weight[..., 0], drawn.weight[..., 2])
    albedo = float(np.mean(drawn.weight[..., 0]))
    assert 0.8 < albedo <= 1.


@pytest.mark.parametrize('cos_o', [1., 0.5, 0.1])
def test_diffuse_under_the_layer_gets_what_the_layer_passes(cos_o):
    """White dielectric = ``1 - F_s(cos_o)`` times plain Lambert, plus the uncoloured layer of a black base."""
    count = 16

    def value(**fields):
        return bsdf.evaluate(material(count, **fields), lanes(UP, count), lanes(polar(np.arccos(cos_o)), count),
                             lanes(polar(0.3, 2.), count), valid(count)).value

    lambert = value(specular=0.)
    np.testing.assert_allclose(lambert, np.cos(0.3) / pi, rtol=1e-12)
    layer = value(base=(0., 0., 0.), specular=0.5)
    f0 = 0.04
    eta = (1 - np.sqrt(f0)) / (1 + np.sqrt(f0))
    passed = 1 - pm.fresnel_dielectric(np.array(cos_o), np.array(eta))[0]
    np.testing.assert_allclose(value(specular=0.5), passed * lambert + layer, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize('theta', [0., 0.6, 1.2, 1.45, 1.55])
def test_default_dielectric_albedo_at_most_one(theta):
    """White base with the default specular 0.5 and roughness 0.5 returns at most what it receives at every angle.

    The diffuse lobe takes only what the specular layer lets through at ``wo``, so the total stays at or below 1
    even at grazing angles, where the layer reflects almost everything.
    """
    rng = np.random.default_rng(13)
    count = 200000
    rows = material(count, specular=0.5, roughness=0.5)
    drawn = bsdf.sample(rows, lanes(UP, count), lanes(polar(theta), count), rng.random((1, count, 4)),
                        valid(count))
    weights = drawn.weight[..., 0]
    albedo = float(np.mean(weights))
    spread = 4 * float(np.std(weights)) / np.sqrt(count)
    assert albedo <= 1. + spread
    # The diffuse base receives 1 - F_s(cos_o) and the white Lambert base returns all of it; the GGX layer returns
    # its single-scattering share. Near grazing F_s(cos_o) goes to 1 while the tilted microfacets reflect far less
    # than that (F_s(wo.h) with wo.h >> cos_o, times G2 / G1), so a single-scattering surface loses much of the
    # light there: about 35 % at theta = 1.45 and 68 % at 1.55. Check the sum against the two shares computed apart.
    f0 = 0.08 * 0.5
    eta = (1 - np.sqrt(f0)) / (1 + np.sqrt(f0))
    diffuse = 1 - float(pm.fresnel_dielectric(np.array(np.cos(theta)), np.array(eta))[0])
    layer, layer_spread = single_scatter_albedo(polar(theta), 0.25, eta, count, np.random.default_rng(14),
                                                transmit=False)
    assert abs(albedo - (diffuse + layer)) < spread + layer_spread
    if theta <= 1.2:
        assert albedo > 0.85


def single_scatter_albedo(wo, alpha, eta, count, rng, transmit):
    """Single-scattering albedo of a white GGX dielectric interface seen from ``wo`` (local frame, +z normal on the
    side of ``wo``) and its 4-sigma spread, from the visible normals of ``pm.ggx_sample_visible``.

    ``eta`` is the index on the side of ``wo`` over the other side. Each microfacet reflects ``F(wo.h)`` of the light.
    With ``transmit`` the rest refracts through it (glass); without, the rest is lost (the specular layer over a
    base). A path that leaves on the wrong side of the surface returns nothing; the others return ``G2 / G1``.
    """
    cos_o = np.full(count, wo[2])
    u1, u2, u3 = rng.random((3, count))
    h = pm.ggx_sample_visible(np.asarray(wo), alpha, u1, u2)
    cos_oh = h @ wo
    fresnel, cos_t = pm.fresnel_dielectric(cos_oh, np.full(count, eta))
    reflected = 2 * cos_oh[:, None] * h - wo
    refracted = pm.refract(np.broadcast_to(wo, (count, 3)), h, np.full(count, eta), cos_t)
    if transmit:
        reflects = u3 < fresnel
        share = np.ones(count)
    else:
        reflects = np.ones(count, bool)
        share = fresnel
    wi = np.where(reflects[:, None], reflected, refracted)
    kept = np.where(reflects, wi[:, 2] > 0, wi[:, 2] < 0)
    weight = np.where(kept, share * pm.ggx_g2(cos_o, np.abs(wi[:, 2]), alpha) / pm.ggx_g1(cos_o, alpha), 0.)
    return float(np.mean(weight)), 4 * float(np.std(weight)) / np.sqrt(count)


def test_estimators_agree():
    """The albedo from cosine-hemisphere proposals of ``evaluate`` equals the mean ``sample`` weight."""
    rng = np.random.default_rng(8)
    count = 400000
    rows = material(count, base=(0.8, 0.5, 0.3), metallic=0.4, roughness=0.6, specular=0.5)
    normal = pm.normalize(np.array([0.2, -0.1, 1.]))
    wo = pm.normalize(np.array([0.5, 0.3, 0.8]))
    normals, wos = lanes(normal, count), lanes(wo, count)
    local, proposal_pdf = pm.cosine_hemisphere(rng.random((1, count)), rng.random((1, count)))
    wi = pm.to_world(local, normals)
    value = bsdf.evaluate(rows, normals, wos, wi, valid(count))
    by_evaluate = np.mean(value.value / proposal_pdf[..., None], axis=(0, 1))
    drawn = bsdf.sample(rows, normals, wos, rng.random((1, count, 4)), valid(count))
    by_sample = np.mean(drawn.weight, axis=(0, 1))
    np.testing.assert_allclose(by_evaluate, by_sample, rtol=0.02)


def test_sampled_pdf_matches_evaluate():
    rng = np.random.default_rng(9)
    shape = (2, 3000)
    rows = random_materials(rng, shape)
    normal = unit(rng, shape)
    wo = toward(rng, normal * np.where(rng.random(shape) < 0.5, 1., -1.)[..., None])
    mask = np.ones(shape, bool)
    drawn = bsdf.sample(rows, normal, wo, rng.random((*shape, 4)), mask)
    value = bsdf.evaluate(rows, normal, wo, drawn.wi, mask)
    smooth = ~drawn.delta & (drawn.pdf > 0)
    assert smooth.sum() > 1000 and drawn.delta.sum() > 100
    np.testing.assert_allclose(drawn.pdf[smooth], value.pdf[smooth], rtol=1e-12)
    np.testing.assert_allclose(drawn.weight[smooth], value.value[smooth] / value.pdf[smooth][..., None], rtol=1e-12)
    assert not np.any(drawn.pdf[drawn.delta])
    lost = ~drawn.delta & (drawn.pdf == 0)
    assert not np.any(drawn.weight[lost])


# Reference: glass


def test_glass_weight_and_fresnel_choice():
    rng = np.random.default_rng(10)
    count = 50000
    base = (0.9, 0.8, 0.7)
    rows = material(count, base=base, transmission=1., ior=1.5)
    wo = polar(np.arccos(0.3))
    drawn = bsdf.sample(rows, lanes(UP, count), lanes(wo, count), rng.random((1, count, 4)), valid(count))
    assert np.all(drawn.delta) and not np.any(drawn.pdf)
    np.testing.assert_allclose(drawn.weight, np.broadcast_to(base, drawn.weight.shape), rtol=1e-12)
    fresnel, _ = pm.fresnel_dielectric(np.array(0.3), np.array(1 / 1.5))
    reflected = ~drawn.transmit
    spread = 4 * np.sqrt(fresnel * (1 - fresnel) / count)
    assert abs(reflected.mean() - fresnel) < spread
    np.testing.assert_allclose(drawn.wi[reflected], np.broadcast_to(pm.reflect(wo, UP), drawn.wi[reflected].shape),
                               atol=1e-12)


def test_glass_mixture_weight():
    """Mixed with diffuse and metal, the glass lobe still delivers ``k_t base`` on average."""
    rng = np.random.default_rng(11)
    count = 100000
    base = np.array([0.8, 0.6, 0.4])
    rows = material(count, base=base, metallic=0.2, roughness=0.3, specular=0.5, transmission=0.6)
    drawn = bsdf.sample(rows, lanes(UP, count), lanes(polar(np.pi / 4), count), rng.random((1, count, 4)),
                        valid(count))
    glass = drawn.delta
    assert 0 < glass.mean() < 1
    ratios = drawn.weight[glass] / base
    np.testing.assert_allclose(ratios, ratios[0, 0], rtol=1e-12)
    np.testing.assert_allclose(ratios[0, 0], 0.8 * 0.6 / glass.mean(), rtol=0.02)
    delivered = np.mean(np.where(glass[..., None], drawn.weight, 0.), axis=(0, 1))
    np.testing.assert_allclose(delivered, 0.8 * 0.6 * base, rtol=0.02)


@pytest.mark.parametrize('theta', [0.1, 0.5, 0.9, 1.3])
def test_refraction_obeys_snell(theta):
    rng = np.random.default_rng(12)
    count = 2000
    ior = 1.5
    rows = material(count, transmission=1., ior=ior)
    wo = polar(theta, 0.7)
    drawn = bsdf.sample(rows, lanes(UP, count), lanes(wo, count), rng.random((1, count, 4)), valid(count))
    through = drawn.transmit
    assert through.any()
    wi = drawn.wi[through]
    np.testing.assert_allclose(np.linalg.norm(wi, axis=-1), 1., rtol=1e-12)
    assert np.all(wi[:, 2] < 0)
    np.testing.assert_allclose(np.linalg.norm(wi[:, :2], axis=-1), np.sin(theta) / ior, rtol=1e-12)
    np.testing.assert_allclose(wi[:, :2], np.broadcast_to(-wo[:2] / ior, wi[:, :2].shape), atol=1e-12)


def test_glass_back_face_exits_with_total_internal_reflection():
    """From inside (``wo`` against the outward normal) the index ratio is ``ior``: beyond the critical angle
    every sample reflects back inside, below it refraction leaves with ``sin_t = ior sin_o``."""
    rng = np.random.default_rng(13)
    count = 2000
    ior = 1.5
    rows = material(count, transmission=1., ior=ior)
    normal = lanes(UP, count)
    steep = -polar(0.3)
    drawn = bsdf.sample(rows, normal, lanes(steep, count), rng.random((1, count, 4)), valid(count))
    out = drawn.wi[drawn.transmit]
    assert len(out) and np.all(out[:, 2] > 0)
    np.testing.assert_allclose(np.linalg.norm(out[:, :2], axis=-1), ior * np.sin(0.3), rtol=1e-12)
    critical = np.arcsin(1 / ior)
    shallow = -polar(critical + 0.1)
    drawn = bsdf.sample(rows, normal, lanes(shallow, count), rng.random((1, count, 4)), valid(count))
    assert np.all(drawn.delta) and not np.any(drawn.transmit)
    np.testing.assert_allclose(drawn.wi, np.broadcast_to(pm.reflect(shallow, -UP), drawn.wi.shape), atol=1e-12)
    assert np.all(drawn.wi[..., 2] < 0)


# Kernels against the reference (NKI simulator)


def kernel_batch(seed, shape=(2, 200), glass_roughness=None):
    """Random float32 materials (roughness >= 0.2), normals, directions, uniforms and a mask."""
    rng = np.random.default_rng(seed)
    rows = random_materials(rng, shape, roughness=(0.2, 1.), glass_roughness=glass_roughness)
    normal = unit(rng, shape)
    side = np.where(rng.random(shape) < 0.7, 1., -1.)[..., None]
    wo = toward(rng, normal * side)
    wi = toward(rng, normal * np.where(rng.random(shape)[..., None] < 0.8, side, -side))
    u = rng.random((*shape, 4))
    mask = rng.random(shape) < 0.9
    return tuple(array.astype(np.float32) for array in (rows, normal, wo, wi, u)) + (mask,)


@pytest.mark.simulator
def test_kernel_evaluate_matches_reference():
    from neuron_sim.render.pathtrace.pathtrace_bsdf import kernel

    rows, normal, wo, wi, _, mask = kernel_batch(20)
    got = kernel.evaluate(rows, normal, wo, wi, mask)
    want = bsdf.evaluate(rows, normal, wo, wi, mask)
    assert got.value.dtype == np.float32 and got.pdf.dtype == np.float32
    np.testing.assert_allclose(got.value, want.value, rtol=2e-3, atol=1e-4)
    np.testing.assert_allclose(got.pdf, want.pdf, rtol=2e-3, atol=1e-4)
    assert not np.any(got.value[~mask]) and not np.any(got.pdf[~mask])


def _stable_lanes(rows, normal, wo, u, mask, drawn, step=2e-3):
    """Lanes whose lobe choice, Fresnel choice and kept or dropped sample do not change when u0, u1 or u2 moves by
    ``step``, and whose sampled direction is not grazing."""
    stable = mask.copy()
    for column in (0, 1, 2):
        for shift in (-step, step):
            moved = u.copy()
            moved[..., column] = np.clip(moved[..., column] + shift, 0., np.float32(1 - 2**-24))
            other = bsdf.sample(rows, normal, wo, moved, mask)
            stable &= (other.delta == drawn.delta) & (other.transmit == drawn.transmit)
            stable &= (other.pdf > 0) == (drawn.pdf > 0)
            if column == 0:
                stable &= np.max(np.abs(other.wi - drawn.wi), axis=-1) < 1e-3
    shading = normal * np.where(np.sum(normal * wo, axis=-1) >= 0, 1., -1.)[..., None]
    return stable & (np.abs(np.sum(shading * drawn.wi, axis=-1)) > 1e-3)


@pytest.mark.simulator
def test_kernel_sample_matches_reference():
    from neuron_sim.render.pathtrace.pathtrace_bsdf import kernel

    rows, normal, wo, _, u, mask = kernel_batch(21)
    got = kernel.sample(rows, normal, wo, u, mask)
    want = bsdf.sample(rows, normal, wo, u, mask)
    assert got.delta.dtype == np.bool_ and got.transmit.dtype == np.bool_
    stable = _stable_lanes(rows, normal, wo, u, mask, want)
    assert stable.sum() > 0.8 * mask.sum()
    np.testing.assert_array_equal(got.delta[stable], want.delta[stable])
    np.testing.assert_array_equal(got.transmit[stable], want.transmit[stable])
    np.testing.assert_allclose(got.wi[stable], want.wi[stable], rtol=2e-3, atol=1e-4)
    np.testing.assert_allclose(got.weight[stable], want.weight[stable], rtol=2e-3, atol=1e-4)
    np.testing.assert_allclose(got.pdf[stable], want.pdf[stable], rtol=2e-3, atol=1e-4)
    for array in got:
        assert not np.any(array[~mask])


@pytest.mark.simulator
def test_kernel_white_diffuse_weight_is_one():
    from neuron_sim.render.pathtrace.pathtrace_bsdf import kernel

    rng = np.random.default_rng(22)
    count = 300
    normal = unit(rng, (1, count))
    wo = toward(rng, normal).astype(np.float32)
    rows = material(count, specular=0., dtype=np.float32)
    drawn = kernel.sample(rows, normal.astype(np.float32), wo, rng.random((1, count, 4)).astype(np.float32),
                          valid(count))
    np.testing.assert_allclose(drawn.weight, 1., rtol=1e-5)
    assert not np.any(drawn.delta)


@pytest.mark.simulator
def test_kernel_arguments_and_cache():
    from neuron_sim.render.pathtrace.pathtrace_bsdf import kernel

    rows, normal, wo, wi, u, mask = kernel_batch(23, shape=(1, 4))
    with pytest.raises(TypeError):
        kernel.evaluate(rows.astype(np.float64), normal, wo, wi, mask)
    with pytest.raises(TypeError):
        kernel.sample(rows, normal, wo, u.astype(np.float64), mask)
    with pytest.raises(ValueError):
        kernel.build('shade')
    with pytest.raises(ValueError):
        kernel.build('sample', G=0)
    assert kernel.build('sample', 1) is kernel.build('sample', 1)
    assert kernel.build('evaluate', 1) is not kernel.build('sample', 1)
    empty = kernel.sample(rows[:, :0], normal[:, :0], wo[:, :0], u[:, :0], mask[:, :0])
    assert empty.wi.shape == (1, 0, 3) and empty.pdf.shape == (1, 0) and empty.delta.dtype == np.bool_


# Rough glass: helpers


def _safe(mask, value):
    return np.where(mask, value, np.ones_like(value))


class _SmoothLobes:
    """The lobe setup of the smooth-glass surface, kept verbatim: reads the first eight material columns."""

    def __init__(self, material, normal, wo, valid):
        self.base = material[..., :3]
        metallic, roughness, specular, transmission, ior = (material[..., column] for column in range(3, 8))
        cos_no = pm.dot(normal, wo)
        self.front = cos_no >= 0
        self.normal = np.where(self.front[..., None], normal, -normal)
        self.cos_o = np.abs(cos_no)
        self.k_m = metallic
        self.k_t = (1 - metallic) * transmission
        self.k_d = (1 - metallic) * (1 - transmission)
        self.f0 = 0.08 * specular
        root = np.sqrt(np.maximum(self.f0, 0))
        self.eta_s = (1 - root) / (1 + root)
        self.alpha = np.maximum(roughness * roughness, ALPHA_MIN)
        self.ior = _safe(ior > 0, ior)
        lum = pm.luminance(self.base)
        reflected = _smooth_dielectric(self.cos_o, self.eta_s, self.f0)
        self.k_diffuse = self.k_d * (1 - reflected)
        p_diffuse = self.k_diffuse * lum
        layer = self.k_d * reflected
        p_glossy = pm.luminance(self.k_m[..., None] * pm.schlick(self.base, self.cos_o) + layer[..., None])
        p_glass = self.k_t * lum
        total = p_diffuse + p_glossy + p_glass
        self.usable = valid & (total > 0) & (self.cos_o > 0)
        total = _safe(self.usable, total)
        zero = np.zeros_like(total)
        self.p_diffuse = np.where(self.usable, p_diffuse / total, zero)
        self.p_glossy = np.where(self.usable, p_glossy / total, zero)
        self.p_glass = np.where(self.usable, p_glass / total, zero)


def _smooth_dielectric(cos, eta, f0):
    reflectance, _ = pm.fresnel_dielectric(cos, eta)
    return np.where(f0 > 0, reflectance, np.zeros_like(reflectance))


def _smooth_pair(lobes, wo, wi):
    normal = lobes.normal
    cos_i = pm.dot(normal, wi)
    above = lobes.usable & (cos_i > 0)
    cos_o = _safe(lobes.usable, lobes.cos_o)
    cos_i = _safe(above, cos_i)
    half = pm.normalize(wo + wi)
    cos_h = pm.dot(normal, half)
    cos_oh = pm.dot(wo, half)
    distribution = pm.ggx_d(cos_h, lobes.alpha)
    quarter = 1 / (4 * cos_o)
    glossy = distribution * pm.ggx_g2(cos_o, cos_i, lobes.alpha) * quarter
    layer = lobes.k_d * _smooth_dielectric(cos_oh, lobes.eta_s, lobes.f0)
    colour = lobes.k_m[..., None] * pm.schlick(lobes.base, cos_oh) + layer[..., None]
    lambert = (lobes.k_diffuse * (1 / pi) * cos_i)[..., None] * lobes.base
    value = colour * glossy[..., None] + lambert
    pdf = (lobes.p_diffuse * (cos_i * (1 / pi))
           + lobes.p_glossy * pm.ggx_g1(cos_o, lobes.alpha) * distribution * quarter)
    value = np.where(above[..., None], value, np.zeros_like(value))
    pdf = np.where(above, pdf, np.zeros_like(pdf))
    return value, pdf


def smooth_evaluate(material, normal, wo, wi, valid):
    """The smooth-glass ``evaluate`` (glass roughness ignored), for the bit-for-bit check."""
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        return _smooth_pair(_SmoothLobes(material, normal, wo, valid), wo, wi)


def smooth_sample(material, normal, wo, u, valid):
    """The smooth-glass ``sample`` (glass roughness ignored), for the bit-for-bit check."""
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        lobes = _SmoothLobes(material, normal, wo, valid)
        shading = lobes.normal
        choice, first, second = u[..., 0], u[..., 1], u[..., 2]
        local, _ = pm.cosine_hemisphere(first, second)
        diffuse_wi = pm.to_world(local, shading)
        half = pm.to_world(pm.ggx_sample_visible(pm.to_local(wo, shading), lobes.alpha, first, second), shading)
        glossy_wi = pm.reflect(wo, half)
        eta = np.where(lobes.front, 1 / lobes.ior, lobes.ior)
        fresnel, cos_t = pm.fresnel_dielectric(lobes.cos_o, eta)
        mirror = first < fresnel
        glass_wi = np.where(mirror[..., None], pm.reflect(wo, shading), pm.refract(wo, shading, eta, cos_t))
        glass_weight = (lobes.k_t / _safe(lobes.p_glass > 0, lobes.p_glass))[..., None] * lobes.base
        diffuse = choice < lobes.p_diffuse
        glass = ~diffuse & (lobes.p_glass > 0) & (choice >= lobes.p_diffuse + lobes.p_glossy)
        other_wi = np.where(diffuse[..., None], diffuse_wi, glossy_wi)
        value, pdf = _smooth_pair(lobes, wo, other_wi)
        positive = pdf > 0
        other_weight = np.where(positive[..., None], value / _safe(positive, pdf)[..., None], np.zeros_like(value))
    usable = lobes.usable
    glass_lane = (glass & usable)[..., None]
    keep = usable[..., None]
    wi = np.where(keep, np.where(glass_lane, glass_wi, other_wi), np.zeros_like(other_wi))
    weight = np.where(keep, np.where(glass_lane, glass_weight, other_weight), np.zeros_like(other_weight))
    pdf = np.where(usable & ~glass, pdf, np.zeros_like(pdf))
    delta = glass & usable
    transmit = delta & ~mirror
    return wi, weight, pdf, delta, transmit


def white_glass(count, roughness, ior=1.5):
    """Pure white glass rows with the given transmission roughness."""
    return material(count, specular=0., transmission=1., ior=ior, transmission_roughness=roughness)


def uniform_sphere(rng, count):
    """``(1, count, 3)`` uniform unit directions; their density is ``1 / (4 pi)``."""
    return unit(rng, (1, count))


# Rough glass: reference


def test_material_rows_have_the_scene_columns():
    assert len(MATERIAL) == 9 and MATERIAL[-1] == 'transmission_roughness'
    rows = material(2, transmission=1., transmission_roughness=0.3)
    assert rows.shape == (1, 2, 9)
    with pytest.raises(ValueError):
        bsdf.evaluate(rows[..., :8], lanes(UP, 2), lanes(polar(0.3), 2), lanes(-UP, 2), valid(2))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_glass_roughness_is_smooth_glass_bit_for_bit(dtype):
    """Rows with ``transmission_roughness = 0`` give exactly the smooth-glass results, also next to rough lanes."""
    rng = np.random.default_rng(30)
    shape = (2, 4000)
    rows = random_materials(rng, shape).astype(dtype)
    normal = unit(rng, shape).astype(dtype)
    wo = toward(rng, normal * np.where(rng.random(shape) < 0.5, 1., -1.)[..., None]).astype(dtype)
    wi = unit(rng, shape).astype(dtype)
    u = rng.random((*shape, 4)).astype(dtype)
    mask = rng.random(shape) < 0.95
    want = smooth_sample(rows, normal, wo, u, mask)
    for got, expected in zip(bsdf.sample(rows, normal, wo, u, mask), want, strict=True):
        np.testing.assert_array_equal(got, expected)
    assert want[3].sum() > 100
    for got, expected in zip(bsdf.evaluate(rows, normal, wo, wi, mask), smooth_evaluate(rows, normal, wo, wi, mask),
                             strict=True):
        np.testing.assert_array_equal(got, expected)

    mixed = rows.copy()
    rough = rng.random(shape) < 0.5
    mixed[..., 8] = np.where(rough, rng.uniform(0.05, 1., shape), 0.).astype(dtype)
    smooth = ~rough
    for got, expected in zip(bsdf.sample(mixed, normal, wo, u, mask), want, strict=True):
        np.testing.assert_array_equal(got[smooth], expected[smooth])
    for got, expected in zip(bsdf.evaluate(mixed, normal, wo, wi, mask), smooth_evaluate(rows, normal, wo, wi, mask),
                             strict=True):
        np.testing.assert_array_equal(got[smooth], expected[smooth])


@pytest.mark.parametrize('roughness', [0.2, 0.5])
@pytest.mark.parametrize('theta, inside', [(0., False), (0.7, False), (1.2, False), (0.3, True), (1.0, True)])
def test_rough_glass_white_furnace(roughness, theta, inside):
    """White rough glass returns at most what it receives (each weight is G2 / G1) and loses little, from both
    sides and beyond the critical angle."""
    rng = np.random.default_rng(31)
    count = 200000
    wo = -polar(theta) if inside else polar(theta, 0.4)
    drawn = bsdf.sample(white_glass(count, roughness), lanes(UP, count), lanes(wo, count), rng.random((1, count, 4)),
                        valid(count))
    assert not np.any(drawn.delta)
    assert np.all(drawn.weight <= 1. + 1e-9) and np.all(drawn.weight >= 0.)
    np.testing.assert_array_equal(drawn.weight[..., 0], drawn.weight[..., 2])
    kept = drawn.weight[..., 0] > 0
    assert np.all(drawn.pdf[kept] > 0) and not np.any(drawn.pdf[~kept]) and not np.any(drawn.transmit[~kept])
    weights = drawn.weight[..., 0]
    albedo = float(np.mean(weights))
    spread = 4 * float(np.std(weights)) / np.sqrt(count)
    assert albedo <= 1. + spread
    # A single-scattering microfacet glass loses the light that would scatter again between microfacets; the loss
    # grows with roughness and obliquity, and is largest from inside beyond the critical angle (about 17 % at
    # roughness 0.5, theta = 1.0). Check against the single-scattering albedo computed apart, and that the loss
    # stays small elsewhere.
    local = np.array([np.sin(theta), 0., np.cos(theta)])
    expected, expected_spread = single_scatter_albedo(local, roughness ** 2, 1.5 if inside else 1 / 1.5, count,
                                                      np.random.default_rng(30), transmit=True)
    assert abs(albedo - expected) < spread + expected_spread
    assert albedo > (0.8 if inside and theta >= 1.0 else 0.9)
    side = np.sign(pm.dot(UP, wo))
    cos_i = drawn.wi[..., 2]
    assert np.all(cos_i[drawn.transmit] * side < 0)
    assert np.all(cos_i[kept & ~drawn.transmit] * side > 0)
    if not inside:
        assert 0.01 < drawn.transmit.mean() < 0.99


@pytest.mark.parametrize('ior', [1.5, 2.2])
def test_rough_glass_reciprocity(ior):
    """``f(wi, wo) = eta^2 f(wo, wi)`` with ``eta`` the index on the side of ``wo`` over the index on the side of
    ``wi`` (1 when both are on one side): the transport form without eta^2 radiance scaling."""
    rng = np.random.default_rng(32)
    shape = (1, 4000)
    rows = np.broadcast_to(white_glass(1, 0.5, ior=ior), (*shape, 9)).copy()
    rows[..., :3] = rng.uniform(0.2, 1., (*shape, 3))
    normal = unit(rng, shape)
    wo = toward(rng, normal * np.where(rng.random(shape) < 0.5, 1., -1.)[..., None], 0.05)
    wi = toward(rng, normal * np.where(rng.random(shape) < 0.5, 1., -1.)[..., None], 0.05)
    forward = bsdf.evaluate(rows, normal, wo, wi, valid(shape[1])).value
    backward = bsdf.evaluate(rows, normal, wi, wo, valid(shape[1])).value
    cos_o, cos_i = pm.dot(normal, wo), pm.dot(normal, wi)
    eta = np.where(cos_o * cos_i > 0, 1., np.where(cos_o >= 0, 1 / ior, ior))
    np.testing.assert_allclose(backward / np.abs(cos_o)[..., None],
                               (eta * eta)[..., None] * forward / np.abs(cos_i)[..., None], rtol=1e-6, atol=1e-12)
    across = cos_o * cos_i < 0
    assert np.count_nonzero(forward[..., 0][across] > 0) > 200
    assert np.count_nonzero(forward[..., 0][~across] > 0) > 200


def test_rough_glass_sampled_pdf_matches_evaluate():
    rng = np.random.default_rng(33)
    shape = (2, 4000)
    rows = random_materials(rng, shape, glass_roughness=(0.05, 1.))
    normal = unit(rng, shape)
    wo = toward(rng, normal * np.where(rng.random(shape) < 0.5, 1., -1.)[..., None])
    mask = np.ones(shape, bool)
    drawn = bsdf.sample(rows, normal, wo, rng.random((*shape, 4)), mask)
    value = bsdf.evaluate(rows, normal, wo, drawn.wi, mask)
    assert not np.any(drawn.delta)
    kept = drawn.pdf > 0
    assert kept.sum() > 0.8 * mask.size and drawn.transmit.sum() > 300
    np.testing.assert_array_equal(drawn.pdf[kept], value.pdf[kept])
    np.testing.assert_allclose(drawn.weight[kept], value.value[kept] / value.pdf[kept][..., None], rtol=1e-12)
    assert not np.any(drawn.weight[~kept]) and not np.any(drawn.transmit[~kept])
    side = pm.dot(normal, wo) * pm.dot(normal, drawn.wi)
    assert np.all(side[drawn.transmit] < 0) and np.all(side[kept & ~drawn.transmit] > 0)


@pytest.mark.parametrize('roughness, theta, inside', [(0.3, 0.4, False), (0.7, 1.0, False), (0.5, 0.3, True)])
def test_rough_glass_pdf_integrates_to_at_most_one(roughness, theta, inside):
    """Over the sphere the pdf of ``evaluate`` integrates to the share of samples that are kept: at most 1, and
    close to 1 for white glass."""
    rng = np.random.default_rng(34)
    count = 400000
    wo = -polar(theta) if inside else polar(theta)
    density = 4 * pi * bsdf.evaluate(white_glass(count, roughness), lanes(UP, count), lanes(wo, count),
                                     uniform_sphere(rng, count), valid(count)).pdf[0]
    total = float(np.mean(density))
    spread = 4 * float(np.std(density)) / np.sqrt(count)
    assert total <= 1. + spread
    assert total > 0.9


@pytest.mark.parametrize('theta', [0.3, 1.0])
def test_rough_glass_estimators_agree(theta):
    """The albedo from uniform sphere proposals of ``evaluate`` equals the mean ``sample`` weight."""
    rng = np.random.default_rng(35)
    count = 400000
    rows = material(count, base=(0.9, 0.7, 0.5), metallic=0.1, roughness=0.4, specular=0.5, transmission=0.7,
                    transmission_roughness=0.7)
    normals, wos = lanes(UP, count), lanes(polar(theta, 1.), count)
    value = bsdf.evaluate(rows, normals, wos, uniform_sphere(rng, count), valid(count))
    by_evaluate = np.mean(value.value * (4 * pi), axis=(0, 1))
    drawn = bsdf.sample(rows, normals, wos, rng.random((1, count, 4)), valid(count))
    by_sample = np.mean(drawn.weight, axis=(0, 1))
    np.testing.assert_allclose(by_evaluate, by_sample, rtol=0.03)


def test_rough_glass_tends_to_smooth_glass():
    """At a small glass roughness, refraction follows Snell's law closely and reflects about as often as the
    smooth Fresnel term says."""
    rng = np.random.default_rng(36)
    count = 50000
    ior, theta = 1.5, 0.6
    wo = polar(theta, 0.3)
    drawn = bsdf.sample(white_glass(count, 0.05, ior=ior), lanes(UP, count), lanes(wo, count),
                        rng.random((1, count, 4)), valid(count))
    fresnel, cos_t = pm.fresnel_dielectric(np.array(np.cos(theta)), np.array(1 / ior))
    snell = pm.refract(wo, UP, 1 / ior, cos_t)
    through = drawn.wi[drawn.transmit]
    assert np.mean(np.arccos(np.clip(through @ snell, -1., 1.))) < 0.05
    assert abs((~drawn.transmit).mean() - fresnel) < 0.02


def test_only_rough_glass_reaches_the_other_side():
    rng = np.random.default_rng(37)
    shape = (1, 2000)
    normal = unit(rng, shape)
    wo, wi = toward(rng, normal), toward(rng, -normal)
    for rows in (random_materials(rng, shape), random_materials(rng, shape, transmission=False,
                                                                glass_roughness=(0.05, 1.))):
        value = bsdf.evaluate(rows, normal, wo, wi, valid(shape[1]))
        assert not np.any(value.value) and not np.any(value.pdf)
    value = bsdf.evaluate(white_glass(shape[1], 0.6), normal, wo, wi, valid(shape[1]))
    # Refraction links wo and wi only through a microfacet that both see from their own side: h along -(wo + ior wi)
    # turned to the side of wo, with wo.h > 0 and wi.h < 0. Entering glass bends rays toward the normal, so only
    # about a fifth of random pairs qualify; exactly those get a density.
    half = -(wo + 1.5 * wi)
    half = half / np.linalg.norm(half, axis=-1, keepdims=True)
    half = np.where((np.sum(half * normal, axis=-1) < 0)[..., None], -half, half)
    linked = (np.sum(wo * half, axis=-1) > 0) & (np.sum(wi * half, axis=-1) < 0)
    np.testing.assert_array_equal(value.pdf > 0, linked)
    assert np.count_nonzero(linked) > 300 and np.all(value.value >= 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_lanes_are_finite_and_zero(dtype):
    zeros = np.zeros((2, 8, 9), dtype)
    vector = np.zeros((2, 8, 3), dtype)
    mask = np.ones((2, 8), bool)
    for array in (*bsdf.evaluate(zeros, vector, vector, vector, mask),
                  *bsdf.sample(zeros, vector, vector, np.zeros((2, 8, 4), dtype), mask)):
        assert np.all(np.isfinite(array)) and not np.any(array)


# Rough glass: kernels against the reference (NKI simulator)


@pytest.mark.simulator
def test_kernel_rough_glass_evaluate_matches_reference():
    from neuron_sim.render.pathtrace.pathtrace_bsdf import kernel

    rows, normal, wo, wi, _, mask = kernel_batch(40, glass_roughness=(0.1, 1.))
    got = kernel.evaluate(rows, normal, wo, wi, mask)
    want = bsdf.evaluate(rows, normal, wo, wi, mask)
    assert np.count_nonzero(want.pdf[pm.dot(normal, wo) * pm.dot(normal, wi) < 0]) > 5
    np.testing.assert_allclose(got.value, want.value, rtol=5e-3, atol=1e-4)
    np.testing.assert_allclose(got.pdf, want.pdf, rtol=5e-3, atol=1e-4)
    assert not np.any(got.value[~mask]) and not np.any(got.pdf[~mask])


@pytest.mark.simulator
def test_kernel_rough_glass_sample_matches_reference():
    from neuron_sim.render.pathtrace.pathtrace_bsdf import kernel

    rows, normal, wo, _, u, mask = kernel_batch(41, glass_roughness=(0.1, 1.))
    rows[..., 8] = np.where(np.random.default_rng(42).random(mask.shape) < 0.25, 0., rows[..., 8])
    got = kernel.sample(rows, normal, wo, u, mask)
    want = bsdf.sample(rows, normal, wo, u, mask)
    stable = _stable_lanes(rows, normal, wo, u, mask, want)
    assert stable.sum() > 0.7 * mask.sum()
    assert np.count_nonzero(want.transmit[stable] & ~want.delta[stable]) > 5
    np.testing.assert_array_equal(got.delta[stable], want.delta[stable])
    np.testing.assert_array_equal(got.transmit[stable], want.transmit[stable])
    np.testing.assert_allclose(got.wi[stable], want.wi[stable], rtol=5e-3, atol=1e-4)
    np.testing.assert_allclose(got.weight[stable], want.weight[stable], rtol=5e-3, atol=1e-4)
    np.testing.assert_allclose(got.pdf[stable], want.pdf[stable], rtol=5e-3, atol=1e-4)
    for array in got:
        assert not np.any(array[~mask])


@pytest.mark.simulator
def test_kernel_rough_glass_white_furnace():
    from neuron_sim.render.pathtrace.pathtrace_bsdf import kernel

    rng = np.random.default_rng(43)
    count = 512
    rows = white_glass(count, 0.4).astype(np.float32)
    drawn = kernel.sample(rows, lanes(UP, count, np.float32), lanes(polar(0.6), count, np.float32),
                          rng.random((1, count, 4)).astype(np.float32), valid(count))
    assert not np.any(drawn.delta) and np.any(drawn.transmit)
    assert np.all(drawn.weight <= 1. + 1e-5) and float(np.mean(drawn.weight)) > 0.8


@pytest.mark.simulator
def test_kernel_zero_lanes_are_finite_and_zero():
    from neuron_sim.render.pathtrace.pathtrace_bsdf import kernel

    zeros = np.zeros((1, 130, 9), np.float32)
    vector = np.zeros((1, 130, 3), np.float32)
    mask = np.ones((1, 130), bool)
    for array in (*kernel.evaluate(zeros, vector, vector, vector, mask),
                  *kernel.sample(zeros, vector, vector, np.zeros((1, 130, 4), np.float32), mask)):
        assert np.all(np.isfinite(array)) and not np.any(array)
