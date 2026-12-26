# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: compare the next humanoid direction.
"""Compare one Newton direction at the accepted humanoid line-search point."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.newton_directions.newton_initial_limit_direction.reference import newton_initial_limit_direction
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.support.cases.humanoid_contact_trace import HUMANOID, record
from tests.solver.linesearch.test_humanoid_newton_row_rate import first_round as first_round
from tests.solver.newton_directions.test_newton_initial_limit_direction_behaviour_2 import PYRAMID, QUADRATIC, SOLVE, _block, _check_block, _search
from tests.primitives.test_chol import _assert_close, check_residual
from tests.solver.core.test_newton_pyramidal_curvature import c_probe
from tests.scenarios.test_newton_search_budget_reset import first_ports


@pytest.fixture
def system(first_round, budget, monkeypatch, record_property):
    from tests.support.mujoco_reference import mjref

    rows, first, slots, _ = first_round
    dtype = first.dtype
    recipe, = (case for case in HUMANOID if case.solver == mujoco.mjtSolver.mjSOL_NEWTON)
    initial, _ = record(recipe, dtype)
    mjm, source = initial.restore()
    source, = testing.staged(mjm, [source], 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    model = loader.put_model(mjm).cast(dtype)
    start = newton_initial_limit_direction(model, rows)
    mjm.opt.iterations, mjm.opt.ls_iterations = 1, budget
    witness = _search(mjm, source, start.qacc[0], first[0], budget, monkeypatch)
    ports = first_ports(witness, budget + 1)
    index = ports.source_index[0]
    point = witness.evaluations[index]
    assert point is witness.accepted and not ports.done_before[0, index]
    alpha = ports.trial_alpha[0, index]
    assert alpha.dtype == point.qacc.dtype == dtype
    np.testing.assert_array_equal(start.qacc[0] + alpha * first[0], point.qacc)
    solved, = testing.staged(mjm, [source], 'mj_fwdConstraint')
    testing.assert_fields({'qacc': point.qacc}, {'qacc': solved.qacc}, SOLVE, 'humanoid', dtype)
    if budget == 3:
        assert alpha > 0 and witness.delta_cost < 0 and np.any(point.qacc != start.qacc[0])
    record_property('accepted_alpha', float(alpha))

    ctx = init_context(model, rows, point.qacc[None])
    grad = newton_generalized_gradient(model, rows, ctx.qacc, ctx.efc_force).grad
    active = rows.efc_active[0] & ctx.active[0]
    curvature = _block(rows, active)
    mass_term = mass_base(model, rows)

    probe, _ = c_probe(mjm, source, point.qacc.astype(np.float64))
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    jac = mjref.efc_J_dense(mjm, probe)
    quadratic = probe.efc_state == QUADRATIC
    assert np.any(quadratic & (probe.efc_type == PYRAMID))
    np.testing.assert_array_equal(active[slots], quadratic)
    force = probe.efc_force
    ref_grad = mass @ point.qacc - source.qfrc_smooth - jac.T @ force
    ref_curvature = np.zeros_like(mass)
    for row in np.flatnonzero(quadratic):
        ref_curvature += probe.efc_D[row] * np.outer(jac[row], jac[row])
    _check_block(curvature, ref_curvature)
    testing.assert_fields({'M': mass_term[0]}, {'M': mass}, 'crb', 'humanoid', dtype)
    testing.assert_fields({'solver_grad': grad[0], 'efc_force': ctx.efc_force[0, slots]},
                          {'solver_grad': ref_grad, 'efc_force': force}, SOLVE, 'humanoid', dtype)
    endpoint = mjm, source, point.qacc, active[slots]
    return mass_term + curvature, grad, (mass + ref_curvature)[None], ref_grad[None], first, start.grad, endpoint


def _check_direction(direction, expected):
    testing.assert_fields({'qacc': direction}, {'qacc': expected}, SOLVE, 'humanoid', direction.dtype)


@pytest.mark.parametrize('budget', [2, 3])
def test_accepted_direction(system):
    hessian, grad, reference, ref_grad, _, _, endpoint = system
    direction = newton_direction(hessian, grad)
    assert direction.dtype == grad.dtype == hessian.dtype
    check_residual(hessian, direction[..., None], -grad[..., None], grad.dtype.name)
    check_residual(reference, direction[..., None], -ref_grad[..., None], grad.dtype.name)
    expected = np.linalg.solve(reference, -ref_grad[..., None])[..., 0]
    _check_direction(direction, expected)
    if direction.dtype == np.float32:
        from tests.support.mujoco_reference import metrics

        mjm, source, qacc, active = endpoint
        results = metrics.check_newton_direction(
            mjm, source, qacc, 'solve_newton@validation', metrics.Tolerances.load(), direction.dtype.name,
            model='humanoid', search=direction[0], grad=grad[0], state=np.where(active, 1, 0))
        assert all(result.ok for result in results), [result.line() for result in results]
    else:
        _assert_close(direction, expected)


@pytest.mark.parametrize('budget', [3])
@pytest.mark.parametrize('stale', ['gradient', 'direction'])
def test_nonzero_update_rejects_stale(system, stale):
    hessian, _, reference, ref_grad, first, old_grad, _ = system
    wrong = newton_direction(hessian, old_grad) if stale == 'gradient' else first
    expected = np.linalg.solve(reference, -ref_grad[..., None])[..., 0]
    with pytest.raises(AssertionError, match='^qacc: .* > '):
        _check_direction(wrong, expected)
