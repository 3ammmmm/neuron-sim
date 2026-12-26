"""Replay staggered Newton histories across two calls on the same batch lanes."""

from dataclasses import dataclass

import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton.newton_commit_point.reference import newton_commit_point
from tests.solver.linesearch.test_budget_ports import check_lane
from tests.support.cases.accepted_budget_witness import accepted_budget_witness
from tests.support.cases.finite_budget_ports import EvaluationTrace, pack_budget_ports
from tests.scenarios.test_newton_search_budget_reset import second_ports
from tests.solver.linesearch.test_search_eval_mask import ledger


@dataclass(frozen=True)
class Record:
    budget: int
    trace: EvaluationTrace
    adopted: int
    start: float
    direction: float
    expected: dict


def record(budget, early, dtype):
    witness = accepted_budget_witness(budget)
    model = witness.mjm
    model.opt.iterations = 2 if early else 1
    solved, = testing.staged(model, [witness.source], 'mj_fwdConstraint')
    stat = solved.solver[int(early)]
    if early:
        ports, direction = second_ports(witness, budget, budget + 1)
        start = witness.accepted.qacc.item()
        columns = ports.trial_alpha, ports.trial_cost, ports.slope, ports.curvature
        points = np.stack(columns, axis=-1)[0, ports.done_before[0] == 0]
        trace = EvaluationTrace(points.astype(dtype), 0, len(points) - 1)
        adopted = ports.source_index.item()
    else:
        start, direction = witness.start.qacc.item(), witness.search.item()
        points = np.asarray([entry.probe for entry in witness.evaluations])
        left = np.flatnonzero(points[:, 2] < 0)[-1]
        right = np.flatnonzero(points[:, 2] > 0)[-1]
        trace = EvaluationTrace(points.astype(dtype), left, right)
        adopted, = (index for index, entry in enumerate(witness.evaluations) if entry is witness.accepted)
        if budget == 4:
            assert witness.accepted is not witness.last_trial
            assert witness.accepted.efc_force.item() * witness.last_trial.efc_force.item() < 0

    assert len(points) == stat.neval <= budget
    assert (stat.neval < budget) == early
    step = (solved.qacc.item() - start) / direction
    assert adopted == np.argmin(abs(points[:, 0] - step))
    expected = dict(ls_step=step, solver_cost=-stat.improvement, qacc=solved.qacc.copy(),
                    efc_force=solved.efc_force.copy())
    return Record(budget, trace, adopted, start, direction, expected)


def replay(model, data, records, dtype):
    traces = [entry.trace for entry in records]
    ports = pack_budget_ports(traces, [entry.adopted for entry in records], width=5)
    bits, balances = ledger([entry.budget for entry in records], ports.done_before)
    for env, entry in enumerate(records):
        trace = entry.trace
        points = trace.points
        calls = np.arange(bits.shape[1]) < len(points)
        np.testing.assert_array_equal(bits[env], calls, strict=True)
        np.testing.assert_array_equal(balances[env], entry.budget - calls.cumsum())
        indices = ports.lo_index[env], ports.hi_index[env], ports.source_index[env]
        assert indices == (trace.lo_index, trace.hi_index, entry.adopted)
        check_lane(ports, env, points, points[trace.lo_index], points[trace.hi_index], points[entry.adopted])

    selected = np.arange(len(records)), ports.source_index
    alpha = ports.trial_alpha[selected]
    start = np.array([entry.start for entry in records], dtype=dtype)[:, None]
    direction = np.array([entry.direction for entry in records], dtype=dtype)[:, None]
    result = newton_commit_point(model, data, start, direction, alpha)
    actual = dict(ls_step=alpha, solver_cost=ports.trial_cost[selected], **result._asdict())
    expected = {key: np.asarray([entry.expected[key] for entry in records]) for key in actual}
    testing.assert_fields(actual, expected, 'solve_newton@training', dtype=dtype)
    return bits, balances, actual


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('budget', [3, 4])
@pytest.mark.parametrize('early_env', [0, 1])
def test_two_searches(dtype, budget, early_env):
    witness = accepted_budget_witness(budget)
    model = loader.put_model(witness.mjm).cast(dtype)
    batch = loader.put_data(witness.mjm, [witness.source] * 2, model, dtype)
    single = loader.put_data(witness.mjm, [witness.source], model, dtype)
    short = record(4 if budget == 3 else 3, True, dtype)
    long = record(budget, False, dtype)
    first = (short, long) if early_env == 0 else (long, short)
    rounds = (first, first[::-1])
    mixed = []
    for records in rounds:
        bits, balances, actual = replay(model, batch, records, dtype)
        mixed.append((bits, balances, actual))
        batch = batch.replace(efc_force=actual['efc_force'])

    for first_done, records, (bits, balances, actual) in zip((early_env, 1 - early_env), rounds, mixed, strict=True):
        counts = bits.sum(axis=1)
        assert counts[first_done] < counts[1 - first_done]
        assert balances[first_done, -1] > 0 == balances[1 - first_done, -1]
        for env, entry in enumerate(records):
            solo_bits, solo_balances, reference = replay(model, single, [entry], dtype)
            np.testing.assert_array_equal(bits[env], solo_bits[0], strict=True)
            np.testing.assert_array_equal(balances[env], solo_balances[0], strict=True)
            lane = {key: values[env:env + 1] for key, values in actual.items()}
            testing.assert_fields(lane, reference, 'solve_newton@training', dtype=dtype)
