# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: mixed-row endpoint reference.
"""Check one Newton handoff with a joint limit and a sliding elliptic contact."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton.newton_commit_point.reference import newton_commit_point
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from neuron_sim.solver.newton.newton_mass_elliptic import mass_elliptic
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.support.cases.accepted_budget_witness import accepted_budget_witness
from tests.primitives.test_chol import check_residual
from tests.constraint.core.test_newton_limit_curvature_reference import _curvature
from tests.solver.linesearch.test_newton_linesearch_budget import observe

KEY = 'solve_newton@validation'
STATE = mujoco.mjtConstraintState


@pytest.fixture(params=[np.float64, np.float32])
def problem(request):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option solver="Newton" cone="elliptic" jacobian="dense" gravity="0 0 0"/>
      <worldbody><geom name="floor" type="plane" size="1 1 .1"/>
        <body><joint type="slide"/><inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
          <body pos="0 0 .09">
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
            <joint type="slide" range="-1 1" ref="1.125"/><geom name="ball" size=".1" mass="1"/>
          </body>
        </body>
      </worldbody>
      <contact><pair geom1="floor" geom2="ball" condim="3" friction="1 2 .01 .01 .01"/></contact>
    </mujoco>''')
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = [.25, -.5, .25, .5]
    mujoco.mj_forward(mjm, source)
    source.efc_aref[:] = 0
    kinds = mujoco.mjtConstraint
    np.testing.assert_array_equal(source.efc_type, [kinds.mjCNSTR_LIMIT_JOINT] + [kinds.mjCNSTR_CONTACT_ELLIPTIC] * 3)
    assert source.contact.mu[0] == 1
    return mjm, source, request.param


def reference(mjm, source, qacc):
    """Differentiate D/4 (||friction * tangent|| - normal)^2 in the sliding zone."""
    jac = source.efc_J.reshape(source.nefc, mjm.nv)
    jar = jac @ qacc - source.efc_aref
    mujoco.mj_constraintUpdate(mjm, source, jar, None)
    np.testing.assert_array_equal(source.efc_state[1:], STATE.mjCNSTRSTATE_CONE)
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    assert mass[0, -1] != 0 and jac[0, -1] * jac[1, -1] != 0
    grad = mass @ qacc - source.qfrc_smooth - jac.T @ source.efc_force
    limit = source.efc_D[0] * np.outer(jac[0], jac[0])
    tangent = source.contact.friction[0, :2, None] * jac[2:]
    scaled = source.contact.friction[0, :2] * jar[2:]
    radius = np.linalg.norm(scaled)
    unit = scaled / radius
    slope = unit @ tangent - jac[1]
    bend = tangent.T @ (np.eye(2) - np.outer(unit, unit)) @ tangent / radius
    cone = source.efc_D[1] / 2 * (np.outer(slope, slope) + (radius - jar[1]) * bend)
    assert np.any(cone[-1, 1:3] != 0)
    return mass, limit, cone, grad


@pytest.mark.parametrize('start,search,iterations', [
    ((-1, -4, 0, 1), (-3, 4, -2, -2), 0),
    ((-5, 4, 5, 1), (-4, -4, -5, -2), 0),
    ((2, -4, 4, -3), (2, -1, -5, 5), 1),
    ((1, -2, -5, -3), (2, -3, 0, 4), 1),
], ids=['retain-axis', 'retain-oblique', 'advance-turn', 'advance-slide'])
def test_mixed_record(problem, start, search, iterations, monkeypatch):
    mjm, source, dtype = problem
    mjm.opt.ls_iterations = iterations + 2
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    start, search = np.array([start], dtype), np.array([search], dtype)
    ctx = replace(init_context(model, data, start), search=search)
    trace, selected, delta = observe((model, data, ctx), monkeypatch)
    steps = [alpha for _, _, alpha in trace]
    assert selected in steps
    if iterations:
        steps.append(steps[1] / 2)
    assert selected in steps[:-1] and steps[-1] > 0
    if iterations:
        assert selected > 0 and delta < 0
    else:
        assert selected == delta == 0
    check_handoff(mjm, source, model, data, start, search, selected, steps[-1], monkeypatch)


@pytest.mark.parametrize('budget', [2, 4])
def test_budget_replay(problem, budget, monkeypatch):
    """Replay recorded finite-budget step lengths on a path crossing the limit in the opposite direction."""
    mjm, source, dtype = problem
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    record = accepted_budget_witness(budget)
    start = np.array([[1, 3, -2, -3]], dtype)
    search = np.array([[-1, -2, 3, 6]], dtype)
    check_handoff(mjm, source, model, data, start, search, record.accepted.probe.alpha,
                  record.last_trial.probe.alpha, monkeypatch)


def check_handoff(mjm, source, model, data, start, search, selected, last, monkeypatch):
    from tests.support.mujoco_reference import metrics

    dtype = start.dtype
    rows = np.flatnonzero(data.efc_active[0])
    jac = source.efc_J.reshape(source.nefc, mjm.nv)
    trial = start[0].astype(float) + last * search[0].astype(float)
    mujoco.mj_constraintUpdate(mjm, source, jac @ trial - source.efc_aref, None)
    last_active = source.efc_state[0] == STATE.mjCNSTRSTATE_QUADRATIC
    stale = np.zeros_like(data.efc_force)
    stale[0, rows] = source.efc_force
    data = data.replace(efc_force=stale)
    expected = start[0].astype(float) + selected * search[0].astype(float)
    mass, limit, cone, gradient = reference(mjm, source, expected)
    active = source.efc_state == STATE.mjCNSTRSTATE_QUADRATIC
    assert active[0] != last_active
    hessian = mass + active[0] * limit + cone

    point = newton_commit_point(model, data, start, search, np.array([selected], dtype))
    testing.assert_fields(dict(qacc=point.qacc[0], efc_force=point.efc_force[0, rows]),
                          dict(qacc=expected, efc_force=source.efc_force), KEY, dtype=dtype)
    ctx = init_context(model, data, point.qacc)
    np.testing.assert_array_equal(ctx.active[0, rows], active)
    grad = newton_generalized_gradient(model, data, *point).grad
    limit_term = _curvature(model, data, ctx) - mass_base(model, data)
    system = mass_elliptic(model, data, ctx) + limit_term
    direction = newton_direction(system, grad)
    assert grad.dtype == direction.dtype == system.dtype == dtype
    testing.assert_fields({'M': system[0]}, {'M': hessian}, 'crb', dtype=dtype)
    check_residual(system, direction[..., None], -grad[..., None], dtype.name)
    if dtype == np.float64:
        dense = np.linalg.solve(hessian, -gradient)
        testing.assert_fields(dict(qacc=direction[0], qfrc_constraint=grad[0]),
                              dict(qacc=dense, qfrc_constraint=gradient), KEY)
    args = mjm, source, point.qacc[0], KEY, metrics.Tolerances.load(), dtype.name
    scores = metrics.check_newton_direction(*args, search=direction[0], grad=grad[0])
    assert all(score.ok for score in scores), [score.line() for score in scores]
    for wrong in (mass + last_active * limit + cone, mass + active[0] * limit):
        score, = metrics.check_newton_direction(*args, search=np.linalg.solve(wrong, -gradient))
        assert not score.ok, score.line()
    last_ctx = init_context(model, data, trial[None].astype(dtype))
    stale_system = mass_elliptic(model, data, last_ctx) + limit_term
    stale_grad = newton_generalized_gradient(model, data, point.qacc, stale).grad
    for mixed in (newton_direction(stale_system, grad), newton_direction(system, stale_grad)):
        score, = metrics.check_newton_direction(*args, search=mixed[0])
        assert not score.ok, score.line()
