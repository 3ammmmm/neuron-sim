# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
"""Line-search friction input with a stiffer row; accepted-budget replay, C exit, stop decision."""

from copy import copy
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.support.cases import accepted_budget_witness as replay
from tests.solver.linesearch.test_linesearch_trace import c_search, evaluations
from tests.solver.linesearch.test_newton_accepted_improvement_stop import another_round
from tests.solver.linesearch.test_newton_linesearch_budget import Point, problem


def friction_input(budget, equality):
    _, mjm, source, _, _ = problem(budget, equality)
    mjm.dof_solimp[0, :2] = 15 / 16
    mjm.opt.tolerance = 1 / 6
    source, = testing.staged(mjm, [source], 'mj_fwdPosition', 'mj_fwdVelocity',
                             'mj_fwdActuation', 'mj_fwdAcceleration')
    sample = copy(source)
    start = source.qacc_smooth.item()
    assert start == 0.5 and source.M.item() == source.efc_J.item() == 1 and source.efc_aref.item() == 0

    def row_terms(qacc):
        cost = np.empty(1)
        mujoco.mj_constraintUpdate(mjm, sample, np.array([qacc]), cost)
        quadratic = sample.efc_state.item() == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
        return cost.item(), -sample.efc_force.item(), sample.efc_D.item() if quadratic else 0.

    initial_cost, gradient, stiffness = row_terms(start)
    direction = -gradient / (1 + stiffness)
    assert direction == -1

    def point(alpha):
        displacement = alpha * direction
        cost, grad, stiff = row_terms(start + displacement)
        return Point(alpha, 0.5 * displacement**2 + cost - initial_cost,
                     direction * (displacement + grad), direction**2 * (1 + stiff))

    model = loader.put_model(mjm)
    data = loader.put_data(mjm, [source], model, model.dtype)
    ctx = init_context(model, data, data.qacc_smooth)
    return (model, data, replace(ctx, search=np.full_like(ctx.qacc, direction))), mjm, source, point, row_terms


@pytest.fixture
def witness(monkeypatch):
    monkeypatch.setattr(replay, 'problem', friction_input)
    return replay.accepted_budget_witness(4)


def test_budget_and_adoption(witness):
    entries = witness.evaluations
    assert [entry.origin for entry in entries] == ['start', 'initial Newton', 'secant', 'midpoint']
    (_, _, ctx), mjm, _, point, _ = friction_input(3, False)
    events, chosen = c_search(point, 3, mjm.opt.tolerance * mjm.opt.ls_tolerance * abs(ctx.search.item()))
    assert evaluations(events) == [(entry.probe.alpha, 2 - index) for index, entry in enumerate(entries[:3])]
    accepted, last = witness.accepted, witness.last_trial
    assert accepted is entries[2] and last is entries[3]
    assert accepted.probe.alpha == chosen.alpha == 1 / 3 and last.probe.alpha == 2 / 3

    solved, = testing.staged(witness.mjm, [witness.source], 'mj_fwdConstraint')
    assert solved.solver_niter[0] == 1
    assert solved.solver[0].neval == len(entries) == witness.mjm.opt.ls_iterations == 4
    testing.assert_fields(dict(qacc=accepted.qacc, efc_force=accepted.efc_force, solver_cost=witness.delta_cost),
                          dict(qacc=solved.qacc, efc_force=solved.efc_force, solver_cost=-solved.solver[0].improvement),
                          'solve_newton@training')


def test_threshold_separates_only_last_gain(witness):
    accepted, last = witness.accepted, witness.last_trial
    for entry, qacc, force, delta in [(accepted, 1 / 6, -1., -5 / 18), (last, -1 / 6, 1., -1 / 9)]:
        assert entry.cost - witness.start.cost == entry.probe.delta
        testing.assert_fields(dict(qacc=entry.qacc, efc_force=entry.efc_force, solver_cost=entry.probe.delta),
                              dict(qacc=[qacc], efc_force=[force], solver_cost=delta), 'solve_newton@training')
    grad = abs((accepted.qacc - witness.source.qfrc_smooth - accepted.efc_force).item())
    assert abs(accepted.qacc.item() * witness.source.efc_D.item()) > witness.source.efc_frictionloss.item()
    decrement = 0.5 * grad**2 / witness.source.M.item()
    assert 0 < -last.probe.delta < witness.mjm.opt.tolerance < min(-accepted.probe.delta, grad, decrement)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_only_cost_changes_decision(witness, dtype):
    model = loader.put_model(witness.mjm).cast(dtype)
    model = replace(model, opt=replace(model.opt, iterations=2))
    data = loader.put_data(witness.mjm, [witness.source], model, dtype)
    accepted = witness.accepted
    endpoint = init_context(model, data, accepted.qacc[None].astype(dtype))
    np.testing.assert_array_equal(endpoint.efc_force[0], accepted.efc_force.astype(dtype), strict=True)
    alpha = np.array([accepted.probe.alpha], dtype=dtype)
    for entry, expected in [(accepted, True), (witness.last_trial, False)]:
        delta = np.array([entry.probe.delta], dtype=dtype)
        decision = another_round(model, data, endpoint, 1, (alpha, delta))
        np.testing.assert_array_equal(decision, [expected], strict=True)
