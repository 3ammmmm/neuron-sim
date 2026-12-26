# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
"""Scalar replay of the friction path in MuJoCo 4.1.0 engine_solver.c."""

from dataclasses import dataclass

import mujoco
import numpy as np

from tests.solver.linesearch.test_newton_linesearch_budget import Point, problem


@dataclass(frozen=True)
class Endpoint:
    origin: str
    probe: Point
    qacc: np.ndarray
    efc_force: np.ndarray
    cost: float


@dataclass(frozen=True)
class BudgetWitness:
    mjm: mujoco.MjModel
    source: mujoco.MjData
    search: np.ndarray
    evaluations: tuple[Endpoint, ...]
    start: Endpoint
    accepted: Endpoint

    @property
    def last_trial(self):
        return self.evaluations[-1]

    @property
    def delta_cost(self):
        return self.accepted.cost - self.start.cost


def accepted_budget_witness(budget=4):
    if budget not in (2, 3, 4):
        raise ValueError('only the friction path through the first midpoint is replayed')
    (_, _, ctx), mjm, source, point, row_terms = problem(budget, False)
    search = ctx.search[0].copy()
    gtol = mjm.opt.tolerance * mjm.opt.ls_tolerance * abs(search.item())
    evaluations = []

    def evaluate(origin, alpha):
        probe = point(alpha)
        displacement = alpha * search
        qacc = source.qacc_smooth + displacement
        row_cost, gradient, _ = row_terms(qacc.item())
        endpoint = Endpoint(origin, probe, qacc, np.array([-gradient]), row_cost + 0.5 * displacement.item()**2)
        evaluations.append(endpoint)
        return endpoint

    start = left = evaluate('start', 0.)
    right = evaluate('initial Newton', left.probe.newton())
    assert left.probe.slope < -gtol < 0 < gtol < right.probe.slope
    if len(evaluations) < budget:
        lo, hi = left.probe.alpha, right.probe.alpha
        assert not lo < right.probe.newton() < hi
        fraction = np.clip(-left.probe.slope / (right.probe.slope - left.probe.slope), 0.1, 0.9)
        left = evaluate('secant', lo + fraction * (hi - lo))
        assert start.probe.slope < left.probe.slope < -gtol
        if len(evaluations) < budget:
            assert hi - left.probe.alpha > 0.5 * (hi - lo)
            midpoint = evaluate('midpoint', 0.5 * (left.probe.alpha + hi))
            assert gtol < midpoint.probe.slope < right.probe.slope
            right = midpoint
    best = min((left, right), key=lambda endpoint: (endpoint.probe.delta, abs(endpoint.probe.slope)))
    return BudgetWitness(mjm, source, search, tuple(evaluations), start, best if best.probe.delta < 0 else start)
