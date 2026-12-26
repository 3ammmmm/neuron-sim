# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
"""Independent scalar paths of MuJoCo 4.1.0 engine_solver.c: PrimalSearch."""

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.solver.linesearch.search_eval_mask import search_eval_mask
from tests.solver.linesearch.test_budget_ports import friction
from tests.support.cases.accepted_budget_witness import accepted_budget_witness
from tests.support.cases.finite_budget_ports import EvaluationTrace, pack_budget_ports
from tests.solver.linesearch.test_linesearch_trace import c_search
from tests.solver.linesearch.test_linesearch_batch import search
from tests.solver.linesearch.test_newton_linesearch_budget import Point
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


def early_trace(dtype, budget):
    model, data, ctx = scalar_problem([-3], [1.984375], dtype, iterations=budget, tolerance=0.02)
    start, smooth = ctx.qacc.item(), data.qacc_smooth.item()
    assert ctx.search.item() == data.M.item() == data.efc_D.item() == data.efc_frictionloss.item() == 1
    gtol = model.opt.tolerance * model.opt.ls_tolerance
    points = []

    def evaluate(alpha):
        position = start + alpha
        force = np.clip(position, -1, 1)
        cost = (0.5 * (position - smooth)**2 + force * (position - 0.5 * force)
                - (0.5 * (start - smooth)**2 + abs(start) - 0.5))
        point = Point(alpha, cost, position - smooth + force, 1 + int(abs(position) < 1))
        points.append(point)
        return point

    left = evaluate(0.)
    right = evaluate(left.newton())
    assert left.slope < -gtol < 0 < gtol < right.slope and left.alpha < right.newton() < right.alpha
    assert len(points) < budget
    final = evaluate(right.newton())
    assert abs(final.slope) < gtol and final.delta < 0 and len(points) < budget
    _, alpha, _ = search([smooth], dtype, budget)
    assert final.alpha == alpha.item()
    return np.asarray(points, dtype=dtype)


def ledger(budgets, done_before):
    remaining = np.asarray(budgets, dtype=np.int32)
    bits, balances = [], []
    for done in done_before.T:
        execute, remaining = search_eval_mask(remaining, done)
        bits.append(execute)
        balances.append(remaining)
    return np.stack(bits, axis=1), np.stack(balances, axis=1)


def test_exhausted_but_not_done():
    bits, balances = ledger([2], np.zeros((1, 4), dtype=np.int32))
    np.testing.assert_array_equal(bits, [[True, True, False, False]])
    np.testing.assert_array_equal(balances, [[1, 0, 0, 0]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('early_first', [True, False], ids=['early-first', 'early-last'])
def test_mixed_ledger(dtype, early_first):
    cases = []
    for budget in (2, 3, 4):
        witness = accepted_budget_witness(budget)
        rows = np.asarray([entry.probe for entry in witness.evaluations], dtype=dtype)
        solved, = testing.staged(witness.mjm, [witness.source], 'mj_fwdConstraint')
        if budget == 2:
            assert solved.solver_niter[0] == 0
        else:
            assert solved.solver[0].neval == budget
        reference, adopted = friction(min(3, budget), c_search)
        expected_alpha = reference[:, 0].tolist()
        if budget == 4:
            assert [entry.origin for entry in witness.evaluations] == ['start', 'initial Newton', 'secant', 'midpoint']
            expected_alpha.append(0.5 * (expected_alpha[adopted] + expected_alpha[1]))
        lo, hi = (np.flatnonzero(side)[-1] for side in (rows[:, 2] < 0, rows[:, 2] > 0))
        cases.append((budget, EvaluationTrace(rows, lo, hi), adopted, np.asarray(expected_alpha, dtype=dtype)))

    early = early_trace(dtype, 6)
    final = len(early) - 1
    cases.insert(0 if early_first else len(cases), (6, EvaluationTrace(early, final, final), final, early[:, 0]))
    budgets, traces, adopted, _ = zip(*cases, strict=True)
    ports = pack_budget_ports(traces, adopted, width=7)
    bits, balances = ledger(budgets, ports.done_before)
    for env, (budget, trace, source, expected) in enumerate(cases):
        solo = pack_budget_ports([trace], [source], width=7)
        solo_bits, solo_balances = ledger([budget], solo.done_before)
        np.testing.assert_array_equal(bits[env], solo_bits[0], strict=True)
        np.testing.assert_array_equal(balances[env], solo_balances[0], strict=True)
        calls = np.arange(ports.done_before.shape[1]) < len(expected)
        np.testing.assert_array_equal(bits[env], calls, strict=True)
        np.testing.assert_array_equal(balances[env], budget - np.cumsum(calls, dtype=np.int32), strict=True)
        np.testing.assert_array_equal(ports.trial_alpha[env, bits[env]], expected, strict=True)
