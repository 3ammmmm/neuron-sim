# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
"""Ported from MuJoCo 4.1.0 src/engine/engine_solver.c: scalar PrimalSearch budget witnesses."""

import sys
from dataclasses import replace
from itertools import zip_longest
from typing import NamedTuple
from unittest.mock import Mock, call

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.solver.linesearch.solver_linesearch import reference as public
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


class Point(NamedTuple):
    alpha: float
    delta: float
    slope: float
    curvature: float

    def newton(self):
        return self.alpha - self.slope / self.curvature


def problem(budget, equality):
    start = 2. if equality else 0.5
    joint = '' if equality else 'frictionloss="1" solimpfriction=".8 .8 .001"'
    row = '<equality><joint joint1="x" solimp=".5 .5 .001"/></equality>' if equality else ''
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option solver="Newton" gravity="0 0 0" iterations="1"
      ls_iterations="{budget}" tolerance="1e-8" ls_tolerance="1"><flag warmstart="disable" island="disable"/></option>
      <worldbody><body><joint name="x" type="slide" {joint}/><geom size=".1" mass="1"/></body></worldbody>
      {row}</mujoco>''')
    source = mujoco.MjData(mjm)
    source.qfrc_applied[:] = start
    source, = testing.staged(mjm, [source], 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    model, data, _ = scalar_problem([start], [start], np.float64, budget, mjm.opt.tolerance, equality)
    for name in ('qacc_smooth', 'qfrc_smooth', 'efc_J', 'efc_aref', 'efc_frictionloss'):
        np.testing.assert_array_equal(getattr(data, name).ravel(), getattr(source, name))
    assert source.M.item() == data.M.item() == source.efc_J.item() == 1
    data = data.replace(efc_D=source.efc_D.reshape(1, 1).copy())
    weight = data.efc_D.item()
    limit = np.inf if equality else source.efc_frictionloss.item()

    def row_terms(qacc):
        grad = np.clip(weight * qacc, -limit, limit)
        return grad * (qacc - 0.5 * grad / weight), grad, weight if abs(grad) < limit else 0.

    initial_cost, gradient, stiffness = row_terms(start)
    direction = -gradient / (1 + stiffness)
    assert abs(direction) > mujoco.mjMINVAL
    ctx = init_context(model, data, data.qacc_smooth)
    ctx = replace(ctx, search=np.full_like(ctx.qacc, direction))

    def point(alpha):
        displacement = alpha * direction
        cost, gradient, stiffness = row_terms(start + displacement)
        return Point(alpha, 0.5 * displacement**2 + cost - initial_cost,
                     direction * (displacement + gradient), direction**2 * (1 + stiffness))

    return (model, data, ctx), mjm, source, point, row_terms


def replay(point, budget, gtol):
    """Only the initial-convergence and first bracket/secant paths exercised here."""
    trace = []
    discarded = []

    def evaluate(origin, alpha):
        result = point(alpha)
        trace.append((len(trace) + 1, origin, alpha))
        return result

    initial = left = evaluate('start', 0.)
    right = evaluate('initial Newton', left.newton())
    if abs(right.slope) < gtol and right.delta < 0:
        return trace, discarded, right
    assert left.slope < 0 < right.slope and left.alpha < right.alpha
    if len(trace) < budget:
        for origin in ('one-sided Newton', 'bracket right Newton'):
            candidate = right.newton()
            assert not left.alpha < candidate < right.alpha
            discarded.append((origin, candidate))
        fraction = np.clip(-left.slope / (right.slope - left.slope), 0.1, 0.9)
        trial = evaluate('secant', left.alpha + fraction * (right.alpha - left.alpha))
        assert left.slope < trial.slope < -gtol
        left = trial
    assert len(trace) == budget
    best = min((left, right), key=lambda probe: (probe.delta, abs(probe.slope)))
    return trace, discarded, best if best.delta < 0 else initial


def observe(inputs, monkeypatch):
    trace = []
    prepare = public._prepare

    def recording(*args):
        evaluate, gauss = prepare(*args)

        def recorded(alpha):
            result = evaluate(alpha)
            caller = sys._getframe(1)
            if caller.f_code.co_name == 'newton':
                origin, = (name for name in ('initial', 'lo', 'hi')
                           if caller.f_back.f_locals.get(name) is caller.f_locals['point'])
                label = f'{origin} Newton'
            else:
                label = 'midpoint' if trace else 'start'
            trace.append((len(trace) + 1, label, alpha.item()))
            return result

        return recorded, gauss

    with monkeypatch.context() as patch:
        patch.setattr(public, '_prepare', recording)
        _, alpha, delta = public.linesearch_result(*inputs)
    return trace, alpha.item(), delta.item()


@pytest.mark.parametrize('budget,equality,origins', [
    (2, False, ('start', 'initial Newton')),
    (3, False, ('start', 'initial Newton', 'secant')),
    (3, True, ('start', 'initial Newton')),
], ids=['reject-last', 'one-more-evaluation', 'early-convergence'])
def test_search_budget(budget, equality, origins, monkeypatch, record_property):
    inputs, mjm, source, point, row_terms = problem(budget, equality)
    direction = inputs[2].search.item()
    evaluator = Mock(wraps=point)
    trace, discarded, accepted = replay(evaluator, budget, mjm.opt.tolerance * mjm.opt.ls_tolerance * abs(direction))
    assert evaluator.call_args_list == [call(alpha) for _, _, alpha in trace]
    assert [(index, origin) for index, origin, _ in trace] == list(enumerate(origins, 1))
    assert bool(discarded) == ('secant' in origins)
    for _, candidate in discarded:
        assert candidate not in [alpha for _, _, alpha in trace]

    solved, = testing.staged(mjm, [source], 'mj_fwdConstraint')
    qacc = source.qacc_smooth + accepted.alpha * direction
    count = int(accepted.alpha != 0.)
    testing.assert_fields({'qacc': qacc, 'efc_force': np.array([-row_terms(qacc.item())[1]]), 'solver_niter': [count]},
                          {'qacc': solved.qacc, 'efc_force': solved.efc_force, 'solver_niter': solved.solver_niter[:1]},
                          'solve_newton@training')
    if count:
        assert solved.solver[0].neval == len(trace)
        testing.assert_fields({'solver_cost': np.array(-accepted.delta)},
                              {'solver_cost': solved.solver[0].improvement}, 'solve_newton@training')
    else:
        assert accepted.alpha != trace[-1][2] and accepted.delta == 0

    observed = observe(inputs, monkeypatch)
    record_property('reference', str((trace, discarded, accepted.alpha, accepted.delta)))
    record_property('public', str(observed))
    first = next((pair for pair in zip_longest(trace, observed[0]) if pair[0] != pair[1]), None)
    record_property('first_different_evaluation', str(first))
