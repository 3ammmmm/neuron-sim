"""Check MuJoCo 4.1.0 PrimalSearch (engine_solver.c) across Newton iterations."""

from copy import copy

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from tests.support.cases.accepted_budget_witness import accepted_budget_witness
from tests.support.cases.finite_budget_ports import EvaluationTrace, pack_budget_ports
from tests.solver.linesearch.test_linesearch_trace import c_search, evaluations
from tests.solver.linesearch.test_newton_linesearch_budget import Point


def first_ports(witness, width):
    rows = witness.evaluations
    adopted, = (index for index, row in enumerate(rows) if row is witness.accepted)
    left = max(index for index, row in enumerate(rows) if row.probe.slope < 0)
    right = max(index for index, row in enumerate(rows) if row.probe.slope > 0)
    trace = EvaluationTrace(np.asarray([row.probe for row in rows]), left, right)
    return pack_budget_ports([trace], [adopted], width)


def second_ports(witness, budget, width):
    model, sample = witness.mjm, copy(witness.source)
    start = witness.accepted.qacc.item()

    def terms(qacc):
        cost = np.empty(1)
        residual = sample.efc_J * qacc - sample.efc_aref
        mujoco.mj_constraintUpdate(model, sample, residual, cost)
        offset = qacc - sample.qacc_smooth.item()
        curved = sample.efc_state.item() == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
        return cost.item() + 0.5 * offset**2, offset - sample.efc_force.item(), 1 + curved * sample.efc_D.item()

    initial_cost, gradient, curvature = terms(start)
    direction = -gradient / curvature
    points = []

    def evaluate(alpha):
        cost, grad, hess = terms(start + alpha * direction)
        point = Point(alpha, cost - initial_cost, grad * direction, hess * direction**2)
        points.append(point)
        return point

    events, chosen = c_search(evaluate, budget, model.opt.tolerance * model.opt.ls_tolerance * abs(direction))
    assert evaluations(events) == [(point.alpha, budget - index) for index, point in enumerate(points, 1)]
    adopted, = (index for index, point in enumerate(points) if point is chosen)
    assert len(points) == 2 and chosen is points[1]
    trace = EvaluationTrace(np.asarray(points), 0, adopted)
    return pack_budget_ports([trace], [adopted], width), direction


def check_exit(ports, start, direction, solved, iteration):
    stat = solved.solver[iteration]
    active = ports.done_before[0] == 0
    assert active.sum() == ports.budget[0] == stat.neval < active.size
    indices, = np.nonzero(active)
    positions = start + direction * ports.trial_alpha[0, indices]
    index = indices[np.argmin(abs(positions - solved.qacc.item()))]
    assert index == ports.source_index[0]
    alpha = ports.trial_alpha[0, index]
    testing.assert_fields(dict(qacc=start + alpha * direction, ls_step=alpha, solver_cost=ports.trial_cost[0, index]),
                          dict(qacc=solved.qacc.item(), ls_step=(solved.qacc.item() - start) / direction,
                               solver_cost=-stat.improvement), 'solve_newton@training')
    return index


@pytest.mark.parametrize('budget', [3, 4])
def test_first_adopted_record(budget):
    witness = accepted_budget_witness(budget)
    solved, = testing.staged(witness.mjm, [witness.source], 'mj_fwdConstraint')
    assert solved.solver_niter[0] == 1 and solved.solver[0].neval == budget
    index = check_exit(first_ports(witness, budget + 1), witness.start.qacc.item(), witness.search.item(), solved, 0)
    assert witness.evaluations[index] is witness.accepted
    assert (witness.accepted is witness.last_trial) == (budget == 3)


@pytest.mark.parametrize('budget', [3, 4])
def test_second_search_has_fresh_budget(budget):
    witness = accepted_budget_witness(budget)
    model = witness.mjm
    model.opt.iterations = 2
    consecutive, = testing.staged(model, [witness.source], 'mj_fwdConstraint')
    assert consecutive.solver_niter[0] == 2
    first_count = consecutive.solver[0].neval
    assert first_count == len(witness.evaluations) == budget

    model.opt.iterations = 1
    model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_WARMSTART)
    source = copy(witness.source)
    source.qacc_warmstart[:] = witness.accepted.qacc
    independent, = testing.staged(model, [source], 'mj_fwdConstraint')
    assert independent.solver_niter[0] == 1

    ports, direction = second_ports(witness, budget, budget + 1)
    start = witness.accepted.qacc.item()
    consecutive_index = check_exit(ports, start, direction, consecutive, 1)
    assert check_exit(ports, start, direction, independent, 0) == consecutive_index
    assert budget - first_count < independent.solver[0].neval <= budget
    testing.assert_fields(dict(qacc=consecutive.qacc, solver_cost=-consecutive.solver[1].improvement),
                          dict(qacc=independent.qacc, solver_cost=-independent.solver[0].improvement),
                          'solve_newton@training')
