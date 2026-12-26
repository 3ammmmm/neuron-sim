from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton.newton_commit_point.reference import newton_commit_point
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_friction_curvature.reference import friction_curvature
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.newton.newton_mass_elliptic import mass_elliptic
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.solver.newton.test_newton_mixed_row_state import constraint_at
from tests.solver.newton.test_newton_friction_cone_direction import KEY, QUAD, STATE, problem
from tests.primitives.test_chol import _assert_close, check_residual
from tests.solver.linesearch.test_newton_linesearch_budget import observe

CONE = STATE.mjCNSTRSTATE_CONE
FREE = STATE.mjCNSTRSTATE_SATISFIED
NEG = STATE.mjCNSTRSTATE_LINEARNEG
POS = STATE.mjCNSTRSTATE_LINEARPOS


def system_at(model, data, ctx):
    loss = friction_curvature(data.efc_J[:, 0], data.efc_D[:, 0], data.efc_frictionloss[:, 0], ctx.Jaref[:, 0])
    return mass_elliptic(model, data, ctx) + loss


def reference(mjm, source, point, branches):
    jar, state, force = constraint_at(mjm, source, point)
    friction, contact = branches
    np.testing.assert_array_equal(state, [friction, contact, contact, contact])
    jac = source.efc_J.reshape(4, mjm.nv)
    weight = source.efc_D
    loss = (friction == QUAD) * weight[0] * np.outer(jac[0], jac[0])
    if contact == CONE:
        scales = source.contact[0].friction[:2]
        tangent = scales[:, None] * jac[2:]
        offset = scales * jar[2:]
        radius = np.linalg.norm(offset)
        radial = tangent.T @ (offset / radius)
        transverse = tangent.T @ tangent - np.outer(radial, radial)
        slope = radial - jac[1]
        cone = weight[1] / 2 * (np.outer(slope, slope) + (1 - jar[1] / radius) * transverse)
    else:
        cone = jac[1:].T @ ((weight[1:] * (state[1:] == QUAD))[:, None] * jac[1:])
    return force, loss, cone


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('start,load,before,accepted,last', [
    ((4, -7, 6, -20), (2, -3, 1, -30), (NEG, QUAD), (QUAD, QUAD), (NEG, QUAD)),
    ((-7, 8, 1, 1), None, (POS, CONE), (QUAD, CONE), (QUAD, CONE)),
    ((-2, -2, -6, 10), None, (QUAD, CONE), (NEG, CONE), (QUAD, CONE)),
    ((7, 0, 6, -4), None, (QUAD, CONE), (QUAD, FREE), (QUAD, CONE)),
    ((4, -7, 6, -9), None, (NEG, QUAD), (QUAD, FREE), (NEG, CONE)),
    ((6, -6, 0, 3), (-3, -3, 2, 1), (NEG, FREE), (QUAD, CONE), (QUAD, CONE)),
    ((6, -6, 0, 2), (-10, -16, 0, 2), (NEG, FREE), (NEG, FREE), (NEG, CONE)),
], ids=['loss-only', 'loss-enter', 'loss-exit', 'cone-release', 'both-release', 'both-enter', 'reject'])
def test_next_direction(dtype, start, load, before, accepted, last, monkeypatch):
    from tests.support.mujoco_reference import metrics

    mjm, source = problem()
    rejected = before == accepted
    mjm.opt.ls_iterations = 2 if rejected else 3
    if load is not None:
        source.qfrc_applied[:] = load
        mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    qacc = np.array([start], dtype=dtype)
    initial = init_context(model, data, qacc)
    gradient = newton_generalized_gradient(model, data, qacc, initial.efc_force).grad
    search = newton_direction(system_at(model, data, initial), gradient)
    trace, alpha, delta = observe((model, data, replace(initial, search=search)), monkeypatch)
    steps = [step for _, _, step in trace]
    assert alpha in steps
    stale = steps[1] if rejected else steps[1] / 2
    assert alpha != stale
    if rejected:
        assert alpha == delta == 0
    else:
        assert alpha > 0 and delta < 0
    level = qacc.dtype.name
    tols = metrics.Tolerances.load()
    scores = metrics.check_line_search(mjm, source, qacc[0], search[0], alpha, -delta, KEY, tols, level)
    trial = qacc + dtype(stale) * search
    tail_force, tail_loss, tail_cone = reference(mjm, source, trial[0], last)
    data = data.replace(efc_force=tail_force[None].astype(dtype))
    commit = newton_commit_point(model, data, qacc, search, np.array([alpha], dtype=dtype))
    point = commit.qacc[0]
    current = init_context(model, data, commit.qacc)
    grad = newton_generalized_gradient(model, data, commit.qacc, commit.efc_force).grad
    system = system_at(model, data, current)
    direction = newton_direction(system, grad)
    assert commit.qacc.dtype == commit.efc_force.dtype == system.dtype == grad.dtype == direction.dtype == dtype
    assert direction[0] @ grad[0] < 0
    check_residual(system, direction[..., None], -grad[..., None], level)
    scores += metrics.check_line_update(mjm, source, qacc[0], search[0], alpha, qacc=point, level=level)
    scores += metrics.check_newton_direction(mjm, source, point, KEY, tols, level, search=direction[0], grad=grad[0])
    assert all(score.ok for score in scores), [score.line() for score in scores]

    _, old_loss, old_cone = reference(mjm, source, qacc[0], before)
    force, loss, cone = reference(mjm, source, point, accepted)
    testing.assert_fields({'efc_force': commit.efc_force}, {'efc_force': force[None]}, KEY, dtype=dtype)
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    expected_grad = mass @ point - source.qfrc_smooth - source.efc_J.reshape(4, mjm.nv).T @ force
    hessian = mass + loss + cone
    expected = np.linalg.solve(hessian, -expected_grad)
    if dtype == np.float64:
        _assert_close(system[0], hessian)
        _assert_close(grad[0], expected_grad)
        _assert_close(direction[0], expected)
    check_residual(hessian[None], direction[..., None], -expected_grad[None, :, None], level)

    for origin, stale_loss, stale_cone in [('start', old_loss, old_cone), ('last', tail_loss, tail_cone)]:
        variants = {}
        if not np.array_equal(stale_loss, loss):
            variants['loss'] = mass + stale_loss + cone
        if not np.array_equal(stale_cone, cone):
            variants['cone'] = mass + loss + stale_cone
        if len(variants) == 2:
            variants['both'] = mass + stale_loss + stale_cone
        assert bool(variants) == (origin == 'last' or not rejected)
        for name, matrix in variants.items():
            wrong = np.linalg.solve(matrix, -expected_grad)
            score, = metrics.check_newton_direction(mjm, source, point, KEY, tols, level, search=wrong)
            assert not score.ok, (origin, name, score.line())
