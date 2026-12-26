# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: mixed PrimalSearch cost probes.
import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.linesearch.equality_search_delta import equality_search_delta
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_equality_curvature.reference import equality_curvature
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from neuron_sim.solver.linesearch.search_delta_sum import search_delta_sum
from neuron_sim.solver.linesearch.search_limit_delta import limit_delta
from neuron_sim.solver.linesearch.search_mass_delta import search_mass_delta
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.linesearch.trial_row_residual.reference import trial_row_residual
from tests.solver.core.test_newton_pyramidal_curvature import c_probe
from tests.solver.newton.test_newton_equality_pyramid_direction_reference import KEY
from tests.solver.newton.test_newton_equality_pyramid_direction_reference import assembled as assembled


def mixed_direction(model, data, ctx, ne):
    grad = newton_generalized_gradient(model, data, ctx.qacc, ctx.efc_force).grad
    mass = mass_base(model, data)
    base = equality_curvature(mass, data.efc_J[:, :ne], data.efc_D[:, :ne], ctx.active[:, :ne])
    jac = data.efc_J[:, ne:]
    weights = np.where(ctx.active[:, ne:], data.efc_D[:, ne:], 0)
    search = newton_direction(base + jac.swapaxes(1, 2) @ (weights[..., None] * jac), grad)
    assert search.dtype == ctx.qacc.dtype and np.all((search * grad).sum(axis=1) < 0)
    return mass, search


def endpoints(mjm, source, points):
    probes, residuals = zip(*(c_probe(mjm, source, point) for point in points), strict=True)
    active = np.stack([probe.efc_state for probe in probes]) == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    assert active[:, :source.ne].all()
    residuals = np.stack(residuals)
    costs = -0.5 * residuals * np.stack([probe.efc_force for probe in probes])
    return residuals, active, costs


def check_cost(actual, expected, dtype):
    testing.assert_fields({'solver_cost': actual}, {'solver_cost': expected}, KEY, dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('steps, enters, leaves', [
    pytest.param([0] * 4, False, False, id='zero'),
    pytest.param([0.5] * 4, False, False, id='before'),
    pytest.param([1] * 4, True, False, id='enter'),
    pytest.param([1.25] * 4, True, True, id='switch'),
    pytest.param([2] * 4, True, True, id='overshoot'),
    pytest.param([0, 0.5, 2, 1.25], True, True, id='mixed'),
])
def test_search_cost(assembled, dtype, steps, enters, leaves):
    mjm, source = assembled
    ne = source.ne
    alpha = np.array(steps, dtype=dtype)
    points = np.zeros((len(alpha), mjm.nv), dtype=dtype)
    frame = source.contact[0].frame.reshape(3, 3)
    points[:, :3] = np.array([[64, 2, -4], [1, -64, -4], [1, 2, -4], [1, 2, 64]]) @ frame[[1, 2, 0]]
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source] * len(alpha), model, dtype)
    ctx = init_context(model, data, points)
    mass, search = mixed_direction(model, data, ctx, ne)
    slope = search_row_slope(data.efc_J, data.efc_active, search)
    trial = trial_row_residual(ctx.Jaref, slope, alpha, data.efc_active)

    start = points.astype(np.float64)
    displacement = alpha.astype(np.float64)[:, None] * search
    _, initial, before = endpoints(mjm, source, start)
    residual, final, after = endpoints(mjm, source, start + displacement)
    np.testing.assert_array_equal(ctx.active, initial)
    assert len(np.unique(initial, axis=0)) == len(alpha)
    assert np.any(~initial & final) == enters
    assert np.any(initial & ~final) == leaves
    testing.assert_fields({'Jaref': trial}, {'Jaref': residual}, KEY, dtype=dtype)
    np.testing.assert_array_equal(trial[:, ne:] < 0, final[:, ne:])

    matrix = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, matrix)
    midpoint_grad = (start + 0.5 * displacement) @ matrix - source.qfrc_smooth
    expected_mass = (displacement * midpoint_grad).sum(axis=1)
    expected_rows = after - before
    expected = expected_mass + expected_rows.sum(axis=1)

    mass_delta = search_mass_delta(mass, points - data.qacc_smooth, search, alpha)
    equality = equality_search_delta(ctx.Jaref[:, :ne], slope[:, :ne], data.efc_D[:, :ne], alpha[:, None])
    pyramid = limit_delta(ctx.Jaref[:, ne:], slope[:, ne:], data.efc_D[:, ne:], alpha[:, None])
    rows = np.concatenate((equality, pyramid), axis=1)
    total = search_delta_sum(mass_delta, rows, data.efc_active)
    check_cost(mass_delta, expected_mass, dtype)
    check_cost(equality, expected_rows[:, :ne], dtype)
    check_cost(pyramid, expected_rows[:, ne:], dtype)
    check_cost(total, expected, dtype)
    assert np.all(rows[~initial & final] > 0)
    assert np.all(rows[initial & ~final] < 0)
    np.testing.assert_array_equal(rows[~initial & ~final], 0)
    np.testing.assert_array_equal(total, mass_delta + rows.sum(axis=1), strict=True)
    for delta in (mass_delta, rows, total):
        np.testing.assert_array_equal(delta[alpha == 0], 0)

    if leaves:
        frozen = np.where(initial, 0.5 * source.efc_D * residual**2, 0) - before
        for wrong in (frozen, expected_rows[:, ne:]):
            wrong_total = expected_mass + wrong.sum(axis=1)
            with pytest.raises(AssertionError, match='solver_cost:'):
                check_cost(wrong_total.astype(dtype), expected, dtype)
