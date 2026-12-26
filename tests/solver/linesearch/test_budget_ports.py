import numpy as np
import pytest

from tests.support.cases.finite_budget_ports import EvaluationTrace, pack_budget_ports
from tests.solver.linesearch.test_linesearch_trace import c_search
from tests.solver.linesearch.test_linesearch_batch import capture
from tests.scenarios.test_linesearch_frozen_interval import run_trace
from tests.solver.linesearch.test_newton_linesearch_budget import problem, replay
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


def check_lane(ports, env, points, lo, hi, adopted):
    count = len(points)
    packed = np.stack([column[env] for column in (ports.trial_alpha, ports.trial_cost,
                                                  ports.slope, ports.curvature)], axis=1)
    done = ports.done_before[env]
    np.testing.assert_array_equal(done, (np.arange(len(done)) >= count).astype(np.int32), strict=True)
    assert ports.budget[env] == count
    np.testing.assert_array_equal(packed[done == 0], points, strict=True)
    for offset, expected in ((ports.lo_index[env], lo), (ports.hi_index[env], hi),
                             (ports.source_index[env], adopted)):
        assert 0 <= offset < count
        np.testing.assert_array_equal(packed[offset], expected, strict=True)


def friction(budget, search):
    inputs, model, _, objective, _ = problem(budget, False)
    points = []

    def record(alpha):
        points.append(objective(alpha))
        return points[-1]

    result = search(record, budget, model.opt.tolerance * model.opt.ls_tolerance * abs(inputs[2].search.item()))
    adopted = next(offset for offset, point in enumerate(points) if point is result[-1])
    return np.asarray(points), adopted


def test_friction_budgets():
    budgets = (2, 3)
    traces, indices = [], []
    for budget in budgets:
        points, adopted = friction(budget, c_search)
        left = np.flatnonzero(points[:, 2] < 0)[-1]
        right, = np.flatnonzero(points[:, 2] > 0)
        traces.append(EvaluationTrace(points, left, right))
        indices.append(adopted)
    ports = pack_budget_ports(traces, indices, 3)
    assert ports.trial_alpha.shape == (2, 3)
    for env, budget in enumerate(budgets):
        points, adopted = friction(budget, replay)
        assert len(points) == budget
        check_lane(ports, env, points, points[0 if budget == 2 else 2], points[1], points[adopted])
    assert ports.source_index.tolist() == [0, 2]


def public_history(smooth, dtype):
    inputs = scalar_problem([-3] * len(smooth), smooth, dtype, iterations=4, tolerance=0.02)
    histories, (_, alpha, delta) = capture(inputs)
    intervals, _ = run_trace(smooth, dtype)
    return histories, intervals, np.stack((alpha, delta), axis=-1)


def unique_index(rows, value):
    offset, = np.flatnonzero(np.all(rows == value, axis=1))
    return offset


@pytest.mark.parametrize('smooth', [(1.984375, 0.8125), (0.8125, 1.984375)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_exit(smooth, dtype):
    probes, rounds, chosen = public_history(smooth, dtype)
    _, lo, hi = rounds[-1]
    traces, indices = [], []
    for env, points in enumerate(probes):
        traces.append(EvaluationTrace(points, unique_index(points, lo[env]), unique_index(points, hi[env])))
        indices.append(unique_index(points[:, :2], chosen[env]))
    ports = pack_budget_ports(traces, indices, 8)
    for env, target in enumerate(smooth):
        solo, intervals, accepted = public_history([target], dtype)
        points = solo[0]
        assert len(points) == (3 if target == 1.984375 else 4)
        _, lo, hi = intervals[-1]
        adopted = unique_index(points[:, :2], accepted[0])
        check_lane(ports, env, points, lo[0], hi[0], points[adopted])


def test_equal_records_keep_explicit_indices():
    points = np.zeros((3, 4), np.float32)
    ports = pack_budget_ports([EvaluationTrace(points, 2, 0)], [1], 4)
    assert ports.done_before.shape == (1, 4)
    assert (ports.lo_index[0], ports.hi_index[0], ports.source_index[0]) == (2, 0, 1)
    check_lane(ports, 0, points, points[2], points[0], points[1])


def test_narrow_port_rejected():
    traces = [EvaluationTrace(np.zeros((count, 4)), 0, 0) for count in (2, 3)]
    with pytest.raises(ValueError, match='environment 1: 3 evaluations exceed port width 2'):
        pack_budget_ports(traces, [0, 0], 2)


def test_padding_is_not_selectable():
    with pytest.raises(ValueError, match='outside evaluated prefix'):
        pack_budget_ports([EvaluationTrace(np.zeros((2, 4)), 0, 1)], [2], 3)
