# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: observe second-call PrimalSearch exits.
"""Replay a fresh finite search on the Newton direction at the accepted humanoid point."""

from copy import copy

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from tests.solver.newton_directions.test_newton_initial_limit_direction_behaviour_3 import SOLVE
from tests.solver.newton_directions.test_newton_initial_limit_direction_behaviour_3 import first_round as first_round
from tests.solver.newton_directions.test_newton_initial_limit_direction_behaviour_3 import system as system
from tests.solver.core.test_newton_initial_choice import _candidate_cost
from tests.solver.linesearch.test_newton_linesearch_budget import Point


def _replay(mjm, source, start, search, budget, monkeypatch):
    from tests.support.mujoco_reference import solver32

    problem = solver32.Problem(mjm, source, start.dtype)
    line = solver32.Line(problem, start, problem.M @ start, problem.J @ start - problem.aref, search)
    evaluate = line.eval
    entries = []

    def observe(alpha):
        values = evaluate(alpha)
        entries.append(Point(start.dtype.type(alpha), *values))
        return values

    monkeypatch.setattr(line, 'eval', observe)
    tolerance = mjm.opt.tolerance * mjm.opt.ls_tolerance
    alpha, improvement, _ = solver32.line_search(line, tolerance, budget, problem.scale)
    assert alpha.dtype == improvement.dtype == start.dtype
    assert entries[0].alpha == 0 and entries[0].delta == 0
    index, = (index for index, point in enumerate(entries) if point.alpha == alpha)
    assert entries[index].delta == -improvement
    return entries, index


@pytest.mark.parametrize('budget', [2, 3])
@pytest.mark.parametrize('second_budget', [2, 3, 4])
def test_second_adopted_record(system, budget, second_budget, monkeypatch, record_property):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import solver32

    hessian, grad, _, _, _, _, endpoint = system
    mjm, source, start, _ = endpoint
    search = newton_direction(hessian, grad)[0]
    dtype = start.dtype
    assert search.dtype == dtype and np.any(search)
    mjm.opt.ls_iterations = second_budget
    entries, index = _replay(mjm, source, start, search, second_budget, monkeypatch)
    adopted = entries[index]
    record_property('second_evaluations', str([tuple(map(float, point)) for point in entries]))
    record_property('second_adopted_index', index)
    record_property('second_alpha', float(adopted.alpha))
    record_property('second_delta_cost', float(adopted.delta))

    reference = solver32.Problem(mjm, source, np.float64)
    tolerance = mjm.opt.tolerance * mjm.opt.ls_tolerance
    expected, improvement, _, _ = solver32.search_step(reference, start, search, tolerance, second_budget)
    table = metrics.Tolerances.load(metrics.assets_dir() / 'tolerances_extra.json').for_model('humanoid')
    bounds = table.lookup(SOLVE, 'ls_step', dtype.name)

    def check_step(point):
        result = metrics.check_array('ls_step', point.alpha, expected, *bounds, dtype)
        assert result.ok, f'ls_step: {result.line()}'

    check_step(adopted)
    results = metrics.check_line_search(mjm, source, start, search, adopted.alpha, -adopted.delta,
                                        SOLVE, metrics.Tolerances.load(), dtype.name, model='humanoid')
    assert all(result.ok for result in results), [result.line() for result in results]
    sample = copy(source)
    origin = start.astype(np.float64)
    target = origin + float(adopted.alpha) * search.astype(np.float64)
    delta = _candidate_cost(mjm, sample, target) - _candidate_cost(mjm, sample, origin)
    for cost in (delta, -improvement):
        testing.assert_fields({'solver_cost': adopted.delta}, {'solver_cost': cost}, SOLVE, 'humanoid', dtype)

    mjm.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_WARMSTART)
    warm = copy(source)
    warm.qacc_warmstart[:] = start
    solved, = testing.staged(mjm, [warm], 'mj_fwdConstraint')
    testing.assert_fields({'qacc': start + adopted.alpha * search}, {'qacc': solved.qacc}, SOLVE, 'humanoid', dtype)
    if budget == second_budget == 2:
        assert adopted is entries[0] and adopted is not entries[-1]
        with pytest.raises(AssertionError, match='^ls_step:'):
            check_step(entries[-1])
    else:
        assert adopted.alpha > 0 and adopted.delta < 0
