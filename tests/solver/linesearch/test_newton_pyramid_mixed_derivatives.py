# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: mixed PrimalSearch trial checks.
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.linesearch.linesearch_derivative_sum.reference import linesearch_derivative_sum
from neuron_sim.solver.linesearch.ls_equality_derivatives import ls_equality_derivatives
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_equality_curvature.reference import equality_curvature
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from neuron_sim.solver.linesearch.search_mass_derivatives import search_mass_derivatives
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.linesearch.solver_linesearch.reference import _prepare
from neuron_sim.primitives.support.reference import mul_m
from neuron_sim.solver.linesearch.trial_row_residual.reference import trial_row_residual
from tests.solver.core.test_newton_pyramidal_curvature import c_probe
from tests.solver.newton.test_newton_equality_pyramid_direction_reference import KEY, reference
from tests.solver.newton.test_newton_equality_pyramid_direction_reference import assembled as assembled

FIRST = (64, 2, -4)
SECOND = (1, -64, -4)
ALL = (1, 2, -4)
NONE = (1, 2, 64)


def check(actual, expected):
    testing.assert_fields({'solver_cost': actual}, {'solver_cost': expected}, KEY, dtype=actual.dtype)


def c_terms(mjm, source, start, search, alpha):
    direction = search.astype(np.float64)
    trial = start.astype(np.float64) + float(alpha) * direction
    probe, _ = c_probe(mjm, source, trial)
    mass, equality, pyramid, _ = reference(mjm, probe, trial)
    rate = np.empty(source.nefc)
    mujoco.mj_mulJacVec(mjm, source, rate, direction)
    slopes = -probe.efc_force * rate
    active = probe.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    return active, np.array([
        [direction @ (mass @ trial - source.qfrc_smooth), direction @ mass @ direction],
        [slopes[:source.ne].sum(), direction @ equality @ direction],
        [slopes[source.ne:].sum(), direction @ pyramid @ direction],
    ])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('cases', [
    pytest.param([(FIRST, 0.5, '0111')], id='stay-partial'),
    pytest.param([(FIRST, 0.875, '1111')], id='activate-first'),
    pytest.param([(SECOND, 1.125, '1101')], id='swap-second'),
    pytest.param([(ALL, 1.375, '1010')], id='release-two'),
    pytest.param([(ALL, 1.5, '0000')], id='release-all'),
    pytest.param([(NONE, 0.828125, '0101')], id='activate-two'),
    pytest.param([(FIRST, 1.125, '1011'), (ALL, 1.375, '1010'), (NONE, 0.875, '1111')], id='mixed-batch'),
])
def test_mixed_derivatives(assembled, dtype, cases, monkeypatch):
    from tests.support.mujoco_reference import metrics

    mjm, source = assembled
    components, steps, edges = zip(*cases, strict=True)
    alpha = np.asarray(steps, dtype=dtype)
    start = np.zeros((len(cases), mjm.nv), dtype=dtype)
    start[:, :3] = components @ source.contact[0].frame.reshape(3, 3)[[1, 2, 0]]
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source] * len(cases), model, dtype)
    ctx = init_context(model, data, start)
    grad = newton_generalized_gradient(model, data, start, ctx.efc_force).grad
    eq, contact = slice(None, source.ne), slice(source.ne, source.nefc)
    mass = mass_base(model, data)
    base = equality_curvature(mass, data.efc_J[:, eq], data.efc_D[:, eq], ctx.active[:, eq])
    jac = data.efc_J[:, contact]
    weights = np.where(ctx.active[:, contact], data.efc_D[:, contact], 0)
    search = newton_direction(base + jac.swapaxes(1, 2) @ (weights[..., None] * jac), grad)
    assert search.dtype == grad.dtype == dtype
    assert np.all((search * grad).sum(axis=1) < 0)
    tols = metrics.Tolerances.load()
    expected = []
    for env, step in enumerate(alpha):
        results = metrics.check_newton_direction(mjm, source, start[env], KEY, tols, start.dtype.name,
                                                 search=search[env], grad=grad[env])
        assert all(result.ok for result in results), [result.line() for result in results]
        active, terms = c_terms(mjm, source, start[env], search[env], step)
        np.testing.assert_array_equal(active[contact], [bit == '1' for bit in edges[env]])
        expected.append(terms)

    rate = search_row_slope(data.efc_J, data.efc_active, search)
    residual = trial_row_residual(ctx.Jaref, rate, alpha, data.efc_active)
    quadratic = data.efc_active & (residual < 0)
    quadratic[:, eq] = data.efc_active[:, eq]
    np.testing.assert_array_equal(quadratic[:, contact], [[bit == '1' for bit in mask] for mask in edges])
    mass_terms = search_mass_derivatives(mass, start - data.qacc_smooth, search, alpha)
    results = metrics.check_line_derivatives(
        alpha, start.dtype.name, slope=mass_terms[0], curvature=mass_terms[1],
        mass=dict(M=mass, search=search, offset=start - data.qacc_smooth))
    assert all(result.ok for result in results), [result.line() for result in results]
    slope = residual * data.efc_D * rate
    curvature = data.efc_D * rate**2
    slope[:, eq], curvature[:, eq] = ls_equality_derivatives(
        ctx.Jaref[:, eq], rate[:, eq], data.efc_D[:, eq], alpha[:, None])
    total = linesearch_derivative_sum(*mass_terms, slope, curvature, quadratic)
    evaluate, _ = _prepare(model, data, replace(ctx, search=search), mul_m(model, data, search), rate)
    point = evaluate(alpha)
    expected = np.stack(expected)
    for order, (rows, actual) in enumerate(((slope, point.deriv_0), (curvature, point.deriv_1))):
        assert actual.dtype == total[order].dtype == rows.dtype == dtype
        check(mass_terms[order], expected[:, 0, order])
        check(rows[:, eq].sum(axis=1), expected[:, 1, order])
        check(np.where(quadratic[:, contact], rows[:, contact], 0).sum(axis=1), expected[:, 2, order])
        check(total[order], expected[:, :, order].sum(axis=1))
        check(actual, expected[:, :, order].sum(axis=1))

    if len(cases) > 1:
        before, after = ctx.active[:, contact], quadratic[:, contact]
        assert np.any(before & ~after) and np.any(~before & after) and np.any(before & after)
        stale = linesearch_derivative_sum(*mass_terms, slope, curvature, ctx.active)
        missing = linesearch_derivative_sum(*mass_terms, slope[:, contact], curvature[:, contact], after)
        with pytest.raises(AssertionError, match='solver_cost:'):
            check(stale[1], expected[:, :, 1].sum(axis=1))
        with pytest.raises(AssertionError, match='solver_cost:'):
            check(missing[0], expected[:, :, 0].sum(axis=1))
