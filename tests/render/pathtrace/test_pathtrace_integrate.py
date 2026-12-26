"""Integrator steps of the path tracer: the emission term with its MIS weights and its constant or per-ray
background, the direct-light term, the advance to the next ray with Russian roulette, input checks, finite results
on all-zero lanes, and the kernels against the reference in the NKI simulator.
"""

import numpy as np
import pytest

from neuron_sim.render.pathtrace.pathtrace_integrate import reference
from neuron_sim.render.pathtrace.pathtrace_integrate.static import ADVANCE, DIRECT, EMISSION, PathUpdate


def _heuristic(a, b):
    return a * a / (a * a + b * b)


def _emission_case(nenv=2, nray=5, dtype=np.float32, seed=0):
    """Random emission inputs with every lane valid and hit, and no delta rays."""
    rng = np.random.default_rng(seed)
    shape = (nenv, nray)
    return dict(throughput=rng.uniform(0.1, 1.0, (*shape, 3)).astype(dtype),
                radiance=rng.uniform(0.0, 2.0, (*shape, 3)).astype(dtype),
                hit=np.ones(shape, bool),
                emitted=rng.uniform(0.0, 5.0, (*shape, 3)).astype(dtype),
                background=(0.25, 0.5, 0.75),
                bsdf_pdf=rng.uniform(0.1, 3.0, shape).astype(dtype),
                delta=np.zeros(shape, bool),
                light_pdf=rng.uniform(0.1, 3.0, shape).astype(dtype),
                valid=np.ones(shape, bool))


def _direct_case(nenv=2, nray=5, dtype=np.float32, seed=1):
    """Random direct-light inputs with every lane valid and unoccluded, and area lights only."""
    rng = np.random.default_rng(seed)
    shape = (nenv, nray)
    return dict(throughput=rng.uniform(0.1, 1.0, (*shape, 3)).astype(dtype),
                radiance=rng.uniform(0.0, 2.0, (*shape, 3)).astype(dtype),
                unoccluded=np.ones(shape, bool),
                light_radiance=rng.uniform(0.0, 10.0, (*shape, 3)).astype(dtype),
                light_pdf=rng.uniform(0.1, 3.0, shape).astype(dtype),
                light_delta=np.zeros(shape, bool),
                bsdf_value=rng.uniform(0.0, 0.5, (*shape, 3)).astype(dtype),
                bsdf_pdf=rng.uniform(0.1, 3.0, shape).astype(dtype),
                valid=np.ones(shape, bool))


def _unit(rng, shape):
    v = rng.normal(size=(*shape, 3))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _advance_case(nenv=2, nray=6, dtype=np.float32, seed=2):
    """Random advance inputs with every lane valid and hit and positive weights."""
    rng = np.random.default_rng(seed)
    shape = (nenv, nray)
    return dict(throughput=rng.uniform(0.2, 1.0, (*shape, 3)).astype(dtype),
                position=rng.uniform(-2.0, 2.0, (*shape, 3)).astype(dtype),
                normal=_unit(rng, shape).astype(dtype),
                wi=_unit(rng, shape).astype(dtype),
                weight=rng.uniform(0.1, 1.0, (*shape, 3)).astype(dtype),
                pdf=rng.uniform(0.1, 2.0, shape).astype(dtype),
                delta=rng.random(shape) < 0.5,
                hit=np.ones(shape, bool),
                rr=rng.random(shape).astype(np.float32),
                bounce=0,
                valid=np.ones(shape, bool))


def test_bindings():
    assert EMISSION.reads == ('throughput', 'radiance', 'hit', 'emitted', 'bsdf_pdf', 'delta', 'light_pdf', 'valid')
    assert DIRECT.reads[-1] == ADVANCE.reads[-1] == 'valid'
    assert ADVANCE.writes == PathUpdate._fields


# Emission term


def test_emission_power_heuristic_on_hits():
    case = _emission_case()
    actual = reference.emission(**case)
    weight = _heuristic(case['bsdf_pdf'].astype(np.float64), case['light_pdf'].astype(np.float64))
    expected = case['radiance'] + case['throughput'] * weight[..., None] * case['emitted']
    assert actual.dtype == np.float32 and actual.shape == (2, 5, 3)
    np.testing.assert_allclose(actual, expected, rtol=1e-5)


def test_emission_weight_one_for_camera_and_delta_rays():
    case = _emission_case()
    case['delta'][:] = True
    actual = reference.emission(**case)
    np.testing.assert_allclose(actual, case['radiance'] + case['throughput'] * case['emitted'], rtol=1e-6)


def test_emission_weight_one_without_mis_or_light_pdf():
    case = _emission_case()
    expected = case['radiance'] + case['throughput'] * case['emitted']
    np.testing.assert_allclose(reference.emission(**case, mis=False), expected, rtol=1e-6)
    case['light_pdf'][:] = 0
    np.testing.assert_allclose(reference.emission(**case), expected, rtol=1e-6)


def test_emission_background_on_misses():
    case = _emission_case()
    case['hit'][0, 1:3] = False
    actual = reference.emission(**case)
    background = np.array(case['background'], np.float32)
    expected = case['radiance'][0, 1:3] + case['throughput'][0, 1:3] * background
    np.testing.assert_allclose(actual[0, 1:3], expected, rtol=1e-6)
    hits = case['hit']
    weight = _heuristic(case['bsdf_pdf'][hits], case['light_pdf'][hits])
    np.testing.assert_allclose(actual[hits], case['radiance'][hits]
                               + case['throughput'][hits] * weight[:, None] * case['emitted'][hits], rtol=1e-5)


def test_emission_clamp_scales_the_largest_component():
    case = _emission_case(nenv=1, nray=2)
    case.update(throughput=np.ones((1, 2, 3), np.float32), radiance=np.full((1, 2, 3), 0.5, np.float32),
                emitted=np.array([[[8.0, 4.0, 2.0], [0.5, 0.25, 0.1]]], np.float32), delta=np.ones((1, 2), bool))
    actual = reference.emission(**case, clamp=2.0)
    np.testing.assert_allclose(actual[0, 0], 0.5 + np.array([2.0, 1.0, 0.5]), rtol=1e-6)
    np.testing.assert_allclose(actual[0, 1], 0.5 + np.array([0.5, 0.25, 0.1]), rtol=1e-6)
    unclamped = reference.emission(**case, clamp=0.0)
    np.testing.assert_allclose(unclamped[0, 0], 0.5 + np.array([8.0, 4.0, 2.0]), rtol=1e-6)


def test_emission_invalid_lanes_are_zero_and_dtype_is_kept():
    case = _emission_case(dtype=np.float64)
    case['valid'][1, :2] = False
    actual = reference.emission(**case)
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual[1, :2], 0)
    assert (actual[case['valid']] > 0).all()


def test_emission_per_ray_background_equals_the_constant_form():
    for dtype in (np.float32, np.float64):
        case = _emission_case(dtype=dtype, seed=3)
        case['hit'][:, ::2] = False
        case['valid'][1, 0] = False
        constant = reference.emission(**case)
        case['background'] = np.broadcast_to(np.asarray(case['background'], dtype), (2, 5, 3)).copy()
        per_ray = reference.emission(**case)
        assert per_ray.dtype == constant.dtype == dtype
        np.testing.assert_array_equal(per_ray, constant)


def test_emission_per_ray_background_on_misses():
    case = _emission_case(seed=4)
    rng = np.random.default_rng(5)
    case['hit'] = rng.random((2, 5)) < 0.5
    case['valid'][0, 4] = False
    background = rng.uniform(0.0, 3.0, (2, 5, 3)).astype(np.float32)
    background[case['hit']] = np.nan            # never read on hits
    background[~case['valid']] = np.inf         # never read on invalid lanes
    case['background'] = background
    actual = reference.emission(**case, mis=False)
    assert np.isfinite(actual).all()
    misses = ~case['hit'] & case['valid']
    np.testing.assert_allclose(actual[misses], case['radiance'][misses]
                               + case['throughput'][misses] * background[misses], rtol=1e-6)
    hits = case['hit'] & case['valid']
    np.testing.assert_allclose(actual[hits], case['radiance'][hits]
                               + case['throughput'][hits] * case['emitted'][hits], rtol=1e-6)
    np.testing.assert_array_equal(actual[~case['valid']], 0)


def test_emission_per_ray_background_promotes_the_dtype():
    case = _emission_case()
    case['background'] = np.full((2, 5, 3), 0.5, np.float64)
    assert reference.emission(**case).dtype == np.float64


def test_emission_one_dimensional_array_is_a_constant_background():
    case = _emission_case(seed=6)
    case['hit'][0] = False
    expected = reference.emission(**case)
    case['background'] = np.asarray(case['background'], np.float64)
    np.testing.assert_array_equal(reference.emission(**case), expected)


def test_steps_are_finite_on_all_zero_lanes():
    shape = (2, 4)
    vector, scalar, mask = np.zeros((*shape, 3), np.float32), np.zeros(shape, np.float32), np.zeros(shape, bool)
    valid = np.ones(shape, bool)
    for background in ((0.0, 0.0, 0.0), vector):
        radiance = reference.emission(vector, vector, mask, vector, background, scalar, mask, scalar, valid)
        np.testing.assert_array_equal(radiance, 0)
    radiance = reference.direct(vector, vector, mask, vector, scalar, mask, vector, scalar, valid, clamp=1.0)
    np.testing.assert_array_equal(radiance, 0)
    update = reference.advance(vector, vector, vector, vector, vector, scalar, mask, mask, scalar, 3, valid,
                               rr_depth=0, epsilon=1e-3)
    for field in update[:4]:
        assert np.isfinite(field).all()
    assert not update.alive.any()


def test_invalid_lanes_never_leak_nan():
    case = _emission_case(seed=7)
    case['valid'][0, :3] = False
    for name in ('throughput', 'radiance', 'emitted'):
        case[name][0, :3] = np.nan
    case['bsdf_pdf'][0, :3] = np.nan
    np.testing.assert_array_equal(reference.emission(**case)[0, :3], 0)
    direct = _direct_case(seed=8)
    direct['valid'][1, 1:] = False
    direct['light_radiance'][1, 1:] = np.nan
    direct['throughput'][1, 1:] = np.inf
    np.testing.assert_array_equal(reference.direct(**direct)[1, 1:], 0)


# Direct-light term


def test_direct_power_heuristic_for_area_lights():
    case = _direct_case()
    actual = reference.direct(**case)
    pdf = case['light_pdf'].astype(np.float64)
    weight = _heuristic(pdf, case['bsdf_pdf'].astype(np.float64))
    light = case['bsdf_value'] * case['light_radiance'] / pdf[..., None]
    np.testing.assert_allclose(actual, case['radiance'] + case['throughput'] * weight[..., None] * light, rtol=1e-5)


def test_direct_delta_lights_have_weight_one():
    case = _direct_case()
    case['light_delta'][:] = True
    light = case['bsdf_value'] * case['light_radiance'] / case['light_pdf'][..., None]
    expected = case['radiance'] + case['throughput'] * light
    np.testing.assert_allclose(reference.direct(**case), expected, rtol=1e-5)
    case['light_delta'][:] = False
    np.testing.assert_allclose(reference.direct(**case, mis=False), expected, rtol=1e-5)


def test_direct_zero_when_occluded_or_pdf_zero():
    case = _direct_case()
    case['unoccluded'][0, :2] = False
    case['light_pdf'][1, :3] = 0
    actual = reference.direct(**case)
    np.testing.assert_allclose(actual[0, :2], case['radiance'][0, :2], rtol=0)
    np.testing.assert_allclose(actual[1, :3], case['radiance'][1, :3], rtol=0)
    assert np.isfinite(actual).all()


def test_direct_clamp_and_invalid_lanes():
    case = _direct_case(nenv=1, nray=3)
    case.update(throughput=np.ones((1, 3, 3), np.float32), radiance=np.zeros((1, 3, 3), np.float32),
                light_delta=np.ones((1, 3), bool), light_pdf=np.ones((1, 3), np.float32),
                bsdf_value=np.ones((1, 3, 3), np.float32),
                light_radiance=np.array([[[30.0, 3.0, 0.0], [1.0, 2.0, 3.0], [9.0, 9.0, 9.0]]], np.float32))
    case['valid'][0, 2] = False
    actual = reference.direct(**case, clamp=3.0)
    np.testing.assert_allclose(actual[0, 0], [3.0, 0.3, 0.0], rtol=1e-6)
    np.testing.assert_allclose(actual[0, 1], [1.0, 2.0, 3.0], rtol=1e-6)
    np.testing.assert_array_equal(actual[0, 2], 0)


# Advance


def test_advance_multiplies_throughput_and_carries_the_ray():
    case = _advance_case()
    update = reference.advance(**case, rr_depth=3, epsilon=1e-3)
    assert isinstance(update, PathUpdate)
    assert update.alive.all() and update.alive.dtype == np.bool_
    np.testing.assert_allclose(update.throughput, case['throughput'] * case['weight'], rtol=1e-6)
    np.testing.assert_array_equal(update.direction, case['wi'])
    np.testing.assert_array_equal(update.pdf, case['pdf'])
    np.testing.assert_array_equal(update.delta, case['delta'])
    for field in (update.throughput, update.origin, update.direction, update.pdf):
        assert field.dtype == np.float32


def test_advance_origin_moves_to_the_side_of_the_new_ray():
    shape = (1, 3)
    case = _advance_case(nenv=1, nray=3)
    normal = np.tile(np.array([0.0, 0.0, 1.0], np.float32), (*shape, 1))
    wi = np.array([[[0.6, 0.0, 0.8], [0.6, 0.0, -0.8], [1.0, 0.0, 0.0]]], np.float32)
    position = np.ones((*shape, 3), np.float32)
    case.update(normal=normal, wi=wi, position=position)
    update = reference.advance(**case, rr_depth=5, epsilon=0.01)
    np.testing.assert_allclose(update.origin[0, :, 2], [1.01, 0.99, 1.01], rtol=1e-6)
    np.testing.assert_array_equal(update.origin[..., :2], 1)


def test_advance_dead_lanes_are_zero():
    case = _advance_case(nenv=1, nray=4)
    case['valid'][0, 0] = False
    case['hit'][0, 1] = False
    case['weight'][0, 2] = 0
    update = reference.advance(**case, rr_depth=5, epsilon=1e-3)
    np.testing.assert_array_equal(update.alive[0], [False, False, False, True])
    for field in (update.throughput, update.origin, update.direction):
        np.testing.assert_array_equal(field[0, :3], 0)
    np.testing.assert_array_equal(update.pdf[0, :3], 0)
    assert not update.delta[0, :3].any()


def test_russian_roulette_never_kills_throughput_one_paths():
    nray = 1000
    rng = np.random.default_rng(4)
    case = _advance_case(nenv=1, nray=nray)
    rr = rng.random((1, nray)).astype(np.float32)
    rr[0, :2] = [0.0, np.float32(1 - 2.0**-24)]
    case.update(throughput=np.ones((1, nray, 3), np.float32), weight=np.ones((1, nray, 3), np.float32), rr=rr,
                bounce=4)
    update = reference.advance(**case, rr_depth=1, epsilon=1e-3)
    assert update.alive.all()
    np.testing.assert_array_equal(update.throughput, 1)


def test_russian_roulette_keeps_the_expectation():
    """Stratified roulette draws: the mean throughput over all lanes, dead ones counting 0, equals the input."""
    nray = 200_000
    rng = np.random.default_rng(5)
    rr = rng.permutation((np.arange(nray) + 0.5) / nray).astype(np.float32)[None]
    for colour in ([0.3, 0.1, 0.05], [0.05, 0.02, 0.01], [0.8, 0.9, 0.7]):
        case = _advance_case(nenv=1, nray=nray)
        throughput = np.tile(np.array(colour, np.float32), (1, nray, 1))
        case.update(throughput=throughput, weight=np.ones((1, nray, 3), np.float32), rr=rr, bounce=2)
        update = reference.advance(**case, rr_depth=2, epsilon=1e-3)
        q = max(colour)
        assert abs(update.alive.mean() - q) < 0.01 * q
        np.testing.assert_allclose(update.throughput.astype(np.float64).mean(axis=(0, 1)), colour, rtol=0.01)
        survivors = update.throughput[update.alive]
        np.testing.assert_allclose(survivors, np.broadcast_to(np.array(colour) / q, survivors.shape), rtol=1e-6)


def test_no_roulette_before_rr_depth():
    case = _advance_case()
    case['rr'][:] = np.float32(0.999)
    case['bounce'] = 2
    update = reference.advance(**case, rr_depth=3, epsilon=1e-3)
    assert update.alive.all()
    np.testing.assert_allclose(update.throughput, case['throughput'] * case['weight'], rtol=1e-6)
    roulette = reference.advance(**case, rr_depth=2, epsilon=1e-3)
    assert not roulette.alive[(case['throughput'] * case['weight']).max(-1) < 0.999].any()


def test_advance_keeps_float64():
    case = _advance_case(dtype=np.float64)
    update = reference.advance(**case, rr_depth=0, epsilon=1e-4)
    for field in (update.throughput, update.origin, update.direction, update.pdf):
        assert field.dtype == np.float64


# Input checks


@pytest.mark.parametrize('change,error', [
    (dict(mis=1), TypeError),
    (dict(clamp=-1.0), ValueError),
    (dict(clamp=float('inf')), ValueError),
    (dict(background=(1.0, 2.0)), ValueError),
    (dict(background=(1.0, -2.0, 0.0)), ValueError),
    (dict(hit=np.ones((2, 5), np.float32)), TypeError),
    (dict(throughput=np.ones((2, 5, 3), np.float16)), TypeError),
    (dict(emitted=np.ones((2, 4, 3), np.float32)), ValueError),
    (dict(valid=np.ones(5, bool)), ValueError),
    (dict(background=np.ones((2, 5, 3), np.float16)), TypeError),
    (dict(background=np.ones((2, 4, 3), np.float32)), ValueError),
    (dict(background=np.ones((2, 5), np.float32)), ValueError),
    (dict(background=np.ones((2, 5, 4), np.float32)), ValueError),
    (dict(background='input'), ValueError),
])
def test_emission_rejects(change, error):
    case = _emission_case()
    case.update(change)
    with pytest.raises(error):
        reference.emission(**case)


@pytest.mark.parametrize('change,error', [
    (dict(rr_depth=-1), ValueError),
    (dict(rr_depth=True), TypeError),
    (dict(bounce=1.5), TypeError),
    (dict(epsilon=-1e-3), ValueError),
    (dict(rr=np.zeros((2, 6), np.int32)), TypeError),
    (dict(normal=np.zeros((2, 6), np.float32)), ValueError),
])
def test_advance_rejects(change, error):
    case = _advance_case()
    change = dict(change)
    options = dict(rr_depth=1, epsilon=1e-3)
    for name in ('rr_depth', 'epsilon'):
        if name in change:
            options[name] = change.pop(name)
    case.update(change)
    with pytest.raises(error):
        reference.advance(**case, **options)


# Kernels against the reference (NKI simulator)


@pytest.mark.simulator
@pytest.mark.parametrize('mis,clamp', [(True, 0.0), (False, 0.0), (True, 1.5)])
def test_kernel_emission(mis, clamp):
    from neuron_sim.render.pathtrace.pathtrace_integrate import kernel

    case = _emission_case(nenv=3, nray=150, seed=7)
    rng = np.random.default_rng(8)
    case['hit'] = rng.random((3, 150)) < 0.7
    case['delta'] = rng.random((3, 150)) < 0.3
    case['light_pdf'][rng.random((3, 150)) < 0.2] = 0
    case['valid'] = rng.random((3, 150)) < 0.9
    expected = reference.emission(**case, mis=mis, clamp=clamp)
    actual = kernel.emission(**case, mis=mis, clamp=clamp)
    assert actual.shape == expected.shape and actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=1e-5)


@pytest.mark.simulator
@pytest.mark.parametrize('mis,clamp', [(True, 0.0), (False, 0.0), (True, 2.0)])
def test_kernel_direct(mis, clamp):
    from neuron_sim.render.pathtrace.pathtrace_integrate import kernel

    case = _direct_case(nenv=2, nray=200, seed=9)
    rng = np.random.default_rng(10)
    case['unoccluded'] = rng.random((2, 200)) < 0.7
    case['light_delta'] = rng.random((2, 200)) < 0.3
    case['light_pdf'][rng.random((2, 200)) < 0.1] = 0
    case['valid'] = rng.random((2, 200)) < 0.9
    expected = reference.direct(**case, mis=mis, clamp=clamp)
    actual = kernel.direct(**case, mis=mis, clamp=clamp)
    assert actual.shape == expected.shape and actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=1e-5)


@pytest.mark.simulator
@pytest.mark.parametrize('bounce,rr_depth', [(0, 3), (3, 3), (5, 0)])
def test_kernel_advance(bounce, rr_depth):
    from neuron_sim.render.pathtrace.pathtrace_integrate import kernel

    case = _advance_case(nenv=3, nray=170, seed=11)
    rng = np.random.default_rng(12)
    case['hit'] = rng.random((3, 170)) < 0.8
    case['valid'] = rng.random((3, 170)) < 0.9
    case['weight'][rng.random((3, 170)) < 0.1] = 0
    case['throughput'] *= rng.uniform(0.0, 1.5, (3, 170, 1)).astype(np.float32)
    case['bounce'] = bounce
    expected = reference.advance(**case, rr_depth=rr_depth, epsilon=1e-3)
    actual = kernel.advance(**case, rr_depth=rr_depth, epsilon=1e-3)
    q = np.minimum((case['throughput'].astype(np.float64) * case['weight']).max(-1), 1)
    far = np.abs(case['rr'] - q) > 1e-5 if bounce >= rr_depth else np.ones(q.shape, bool)
    np.testing.assert_array_equal(actual.alive[far], expected.alive[far])
    same = far & expected.alive
    for name in ('throughput', 'origin', 'direction', 'pdf'):
        actual_field, expected_field = getattr(actual, name), getattr(expected, name)
        assert actual_field.shape == expected_field.shape and actual_field.dtype == np.float32
        np.testing.assert_allclose(actual_field[same], expected_field[same], rtol=1e-5, atol=1e-7)
        np.testing.assert_array_equal(actual_field[far & ~expected.alive], 0)
    np.testing.assert_array_equal(actual.delta[far], expected.delta[far])


@pytest.mark.simulator
def test_kernel_rejects_float64_and_caches_builds():
    from neuron_sim.render.pathtrace.pathtrace_integrate import kernel

    case = _emission_case(dtype=np.float64)
    with pytest.raises(TypeError):
        kernel.emission(**case)
    assert kernel.build('direct', 1) is kernel.build('direct', 1, mis=True, clamp=0)
    assert kernel.build('advance', 1, rr_depth=2, epsilon=1e-3, bounce=0) is not kernel.build(
        'advance', 1, rr_depth=2, epsilon=1e-3, bounce=1)
    with pytest.raises(TypeError):
        kernel.build('advance', 1, rr_depth=2)
    with pytest.raises(TypeError):
        kernel.build('emission', 1, rr_depth=2)
    with pytest.raises(ValueError):
        kernel.build('film', 1)


@pytest.mark.simulator
def test_kernel_empty_batches():
    from neuron_sim.render.pathtrace.pathtrace_integrate import kernel

    case = _advance_case(nenv=2, nray=0)
    update = kernel.advance(**case, rr_depth=1, epsilon=1e-3)
    assert update.throughput.shape == (2, 0, 3) and update.alive.shape == (2, 0)
    emission = _emission_case(nenv=0, nray=4)
    assert kernel.emission(**emission).shape == (0, 4, 3)


@pytest.mark.simulator
@pytest.mark.parametrize('mis,clamp', [(True, 0.0), (False, 0.0), (True, 1.5)])
def test_kernel_emission_per_ray_background(mis, clamp):
    from neuron_sim.render.pathtrace.pathtrace_integrate import kernel

    case = _emission_case(nenv=3, nray=150, seed=13)
    rng = np.random.default_rng(14)
    case['hit'] = rng.random((3, 150)) < 0.6
    case['delta'] = rng.random((3, 150)) < 0.3
    case['light_pdf'][rng.random((3, 150)) < 0.2] = 0
    case['valid'] = rng.random((3, 150)) < 0.9
    background = rng.uniform(0.0, 4.0, (3, 150, 3)).astype(np.float32)
    background[case['hit']] = np.nan
    case['background'] = background
    expected = reference.emission(**case, mis=mis, clamp=clamp)
    actual = kernel.emission(**case, mis=mis, clamp=clamp)
    assert actual.shape == expected.shape and actual.dtype == np.float32
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-5)


@pytest.mark.simulator
def test_kernel_emission_per_ray_equals_constant_kernel():
    from neuron_sim.render.pathtrace.pathtrace_integrate import kernel

    case = _emission_case(nenv=2, nray=140, seed=15)
    rng = np.random.default_rng(16)
    case['hit'] = rng.random((2, 140)) < 0.5
    constant = kernel.emission(**case)
    case['background'] = np.broadcast_to(np.asarray(case['background'], np.float32), (2, 140, 3)).copy()
    np.testing.assert_array_equal(kernel.emission(**case), constant)


@pytest.mark.simulator
def test_kernel_emission_input_build():
    from neuron_sim.render.pathtrace.pathtrace_integrate import kernel

    built = kernel.build('emission', 1, background='input')
    assert built is kernel.build('emission', 1, mis=True, clamp=0, background='input')
    assert built is not kernel.build('emission', 1)
    assert built.reads == EMISSION.reads and built.writes == EMISSION.writes
    assert built.input_names == (*EMISSION.reads, 'background')
    assert len(built.shapes) == len(EMISSION.reads) + 1 and tuple(built.shapes[-1]) == (128, 1, 1, 3)
    assert kernel.build('emission', 1).input_names is None
    with pytest.raises(ValueError):
        kernel.build('emission', 1, background='sky')
    case = _emission_case()
    case['background'] = np.zeros((2, 5, 3), np.float64)
    with pytest.raises(TypeError):
        kernel.emission(**case)


@pytest.mark.simulator
def test_kernels_are_finite_on_all_zero_lanes():
    from neuron_sim.render.pathtrace.pathtrace_integrate import kernel

    shape = (2, 140)
    vector, scalar, mask = np.zeros((*shape, 3), np.float32), np.zeros(shape, np.float32), np.zeros(shape, bool)
    for valid in (np.ones(shape, bool), mask):
        for background in ((0.0, 0.0, 0.0), vector):
            for mis, clamp in ((True, 0.0), (True, 2.0), (False, 0.0)):
                radiance = kernel.emission(vector, vector, mask, vector, background, scalar, mask, scalar, valid,
                                           mis=mis, clamp=clamp)
                np.testing.assert_array_equal(radiance, 0)
        for mis, clamp in ((True, 0.0), (True, 2.0), (False, 0.0)):
            radiance = kernel.direct(vector, vector, mask, vector, scalar, mask, vector, scalar, valid, mis=mis,
                                     clamp=clamp)
            np.testing.assert_array_equal(radiance, 0)
        for bounce, rr_depth in ((0, 3), (3, 0)):
            update = kernel.advance(vector, vector, vector, vector, vector, scalar, mask, mask, scalar, bounce, valid,
                                    rr_depth=rr_depth, epsilon=1e-3)
            for field in update[:4]:
                np.testing.assert_array_equal(field, 0)
            assert not update.alive.any() and not update.delta.any()


@pytest.mark.simulator
def test_kernel_masks_are_selects():
    """NaN and inf on masked lanes never reach the outputs of the emission, direct and advance kernels."""
    from neuron_sim.render.pathtrace.pathtrace_integrate import kernel

    case = _emission_case(nenv=2, nray=130, seed=17)
    case['valid'][:, :40] = False
    for name in ('throughput', 'emitted'):
        case[name][:, :40] = np.nan
    case['background'] = np.full((2, 130, 3), np.inf, np.float32)
    np.testing.assert_array_equal(kernel.emission(**case)[:, :40], 0)
    direct = _direct_case(nenv=2, nray=130, seed=18)
    direct['valid'][:, 90:] = False
    direct['light_radiance'][:, 90:] = np.nan
    direct['throughput'][:, 90:] = np.inf
    np.testing.assert_array_equal(kernel.direct(**direct)[:, 90:], 0)
    advance = _advance_case(nenv=2, nray=130, seed=19)
    advance['valid'][:, :50] = False
    advance['throughput'][:, :50] = np.nan
    advance['position'][:, :50] = np.inf
    update = kernel.advance(**advance, rr_depth=5, epsilon=1e-3)
    for field in update[:4]:
        np.testing.assert_array_equal(field[:, :50], 0)
    assert not update.alive[:, :50].any()
