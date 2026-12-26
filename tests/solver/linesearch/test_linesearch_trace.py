# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
"""Ported from MuJoCo 4.1.0 engine_solver.c: instrument the paths of PrimalSearch."""

from dataclasses import replace
from itertools import zip_longest
from typing import NamedTuple
from unittest.mock import Mock

import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.linesearch.solver_linesearch import reference as public
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.solver.linesearch.test_newton_linesearch_budget import problem, replay


class Event(NamedTuple):
    kind: str
    source: str
    alpha: float
    remaining: int


def c_search(point, budget, gtol):
    events = []
    remaining = budget

    def candidate(source, alpha):
        events.append(Event('candidate', source, alpha, remaining))
        return alpha

    def evaluate(source, alpha):
        nonlocal remaining
        assert remaining > 0
        result = point(alpha)
        remaining -= 1
        events.append(Event('evaluate', source, alpha, remaining))
        return result

    initial = left = evaluate('start', candidate('start', 0.))
    right = evaluate('initial Newton', candidate('initial Newton', initial.newton()))
    if abs(right.slope) < gtol and (right.alpha == 0 or right.delta < 0):
        chosen = right
    else:
        assert left.slope < 0 < gtol <= right.slope and left.alpha < right.alpha
        if remaining:
            trial = candidate('one-sided Newton', right.newton())
            assert not left.alpha < trial < right.alpha
            mid = candidate('midpoint fallback', (left.alpha + right.alpha) * 0.5)
            assert left.alpha < mid < right.alpha
            trial = candidate('bracket right Newton', right.newton())
            assert not left.alpha < trial < right.alpha
            fraction = np.clip(-left.slope / (right.slope - left.slope), 0.1, 0.9)
            trial = candidate('secant', left.alpha + fraction * (right.alpha - left.alpha))
            assert left.alpha < trial < right.alpha
            left = evaluate('secant', trial)
            assert initial.slope < left.slope < -gtol
        assert remaining == 0
        best = min((left, right), key=lambda endpoint: (endpoint.delta, abs(endpoint.slope)))
        chosen = best if best.delta < 0 else initial
    events.append(Event('adopt', 'exit', chosen.alpha, remaining))
    return events, chosen


def evaluations(events):
    return [(event.alpha, event.remaining) for event in events if event.kind == 'evaluate']


def check_calls(trace, calls, budget):
    expected = [(float(np.asarray(args.args[0]).item()), budget - index)
                for index, args in enumerate(calls, 1)]
    assert trace == expected, 'evaluation ledger differs from objective calls'


def observe(inputs, monkeypatch):
    prepare = public._prepare
    budget = inputs[0].opt.ls_iterations
    calls = []

    def instrument(*args):
        evaluate, gauss = prepare(*args)

        def measured(alpha):
            result = evaluate(alpha)
            assert alpha.dtype == result.cost.dtype == inputs[0].dtype
            calls.append((alpha.item(), budget - len(calls) - 1))
            return result

        return measured, gauss

    witnesses = []

    def audit(*args):
        evaluate, gauss = prepare(*args)
        witness = Mock(wraps=evaluate)
        witnesses.append(witness)
        return witness, gauss

    with monkeypatch.context() as patch:
        patch.setattr(public, '_prepare', instrument)
        refreshed, alpha, delta = public.linesearch_result(*inputs)
        patch.setattr(public, '_prepare', audit)
        legacy = public.linesearch(*inputs)
    witness, = witnesses
    check_calls(calls, witness.call_args_list, budget)
    np.testing.assert_array_equal(legacy.qacc, refreshed.qacc)
    np.testing.assert_array_equal(refreshed.qacc, inputs[2].qacc + alpha[:, None] * inputs[2].search)
    assert alpha.dtype == delta.dtype == inputs[0].dtype
    return calls, refreshed, alpha[0], delta[0]


@pytest.mark.parametrize('budget,equality', [(2, False), (3, False), (2, True), (3, True)])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_evaluation_trace(budget, equality, dtype, monkeypatch, record_property):
    inputs, mjm, source, point, row_terms = problem(budget, equality)
    direction = inputs[2].search.item()
    gtol = mjm.opt.tolerance * mjm.opt.ls_tolerance * abs(direction)
    witness = Mock(wraps=point)
    events, chosen = c_search(witness, budget, gtol)
    trace = evaluations(events)
    check_calls(trace, witness.call_args_list, budget)
    reference, discarded, adopted = replay(point, budget, gtol)
    assert trace == [(alpha, budget - index) for index, _, alpha in reference]
    assert [(event.source, event.alpha) for event in events if event.source.endswith('Newton')
            and event.kind == 'candidate' and event.source != 'initial Newton'] == discarded
    assert events[-1] == Event('adopt', 'exit', adopted.alpha, budget - len(reference))
    solved, = testing.staged(mjm, [source], 'mj_fwdConstraint')

    def endpoint(probe):
        qacc = source.qacc_smooth + direction * probe.alpha
        return {'qacc': qacc, 'efc_force': np.array([-row_terms(qacc.item())[1]]), 'solver_cost': np.array(probe.delta)}

    fields = endpoint(chosen)
    testing.assert_fields(fields, endpoint(adopted), 'solve_newton@training')
    measured = {'qacc': solved.qacc, 'efc_force': solved.efc_force}
    count = int(adopted.alpha != 0.)
    assert solved.solver_niter[0] == count
    if count:
        assert solved.solver[0].neval == len(trace)
        measured['solver_cost'] = -solved.solver[0].improvement
    else:
        assert trace[-1][0] != chosen.alpha
    testing.assert_fields(fields, measured, 'solve_newton@training')

    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    ctx = init_context(model, data, data.qacc_smooth)
    ctx = replace(ctx, search=inputs[2].search.astype(dtype))
    observed, refreshed, alpha, delta = observe((model, data, ctx), monkeypatch)
    probes = [point(step) for step, _ in observed]
    best = min(probes, key=lambda probe: probe.delta)
    assert alpha.item() == best.alpha
    testing.assert_fields({'qacc': refreshed.qacc[0], 'efc_force': refreshed.efc_force[0], 'solver_cost': delta},
                          endpoint(best), 'solve_newton@training', dtype=dtype)
    pairs = list(zip_longest(trace, observed))
    assert pairs[:2] == [(entry, entry) for entry in trace[:2]]
    first = next(((index, expected, actual) for index, (expected, actual) in enumerate(pairs, 1)
                  if expected != actual), None)
    record_property('c_events', str(events))
    record_property('public_evaluations_and_adoption', str((observed, (alpha.item(), delta.item()))))
    record_property('first_different_evaluation', str(first))


@pytest.mark.parametrize('corruption', ['omit-evaluation', 'charge-discarded-candidate'])
def test_corrupt_trace_detected(corruption):
    budget = 3
    inputs, mjm, _, point, _ = problem(budget, False)
    witness = Mock(wraps=point)
    events, _ = c_search(witness, budget, mjm.opt.tolerance * mjm.opt.ls_tolerance * abs(inputs[2].search.item()))
    if corruption == 'omit-evaluation':
        events.pop(next(index for index, event in enumerate(events) if event.kind == 'evaluate'))
    else:
        index = next(index for index, event in enumerate(events) if event.source == 'bracket right Newton')
        events[index] = events[index]._replace(kind='evaluate', remaining=events[index].remaining - 1)
    with pytest.raises(AssertionError, match='evaluation ledger differs'):
        check_calls(evaluations(events), witness.call_args_list, budget)
