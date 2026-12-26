# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
"""One Newton validation decision, not a replay of the entire solver."""

from dataclasses import replace

import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.solver.linesearch.solver_linesearch import reference as public
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


def friction_case(dtype):
    start = 15 / 32
    model, data, _ = scalar_problem([start], [start], dtype, iterations=4, tolerance=3 / 32)
    data = data.replace(efc_D=np.full_like(data.efc_D, 32))
    ctx = init_context(model, data, data.qacc_smooth)
    return model, data, replace(ctx, search=-np.ones_like(ctx.qacc))


def observe(inputs, monkeypatch):
    """Retain typed LSPoints."""
    trace = []
    prepare = public._prepare

    def recording(*args):
        evaluate, gauss = prepare(*args)

        def recorded(alpha, env=slice(None)):
            point = evaluate(alpha, env)
            full = public.LSPoint(*(np.zeros_like(inputs[2].cost) for _ in point))
            for column, values in zip(full, point, strict=True):
                column[env] = values
            trace.append(full)
            return point

        return recorded, gauss

    with monkeypatch.context() as patch:
        patch.setattr(public, '_prepare', recording)
        endpoint, alpha, delta = public.linesearch_result(*inputs)
    return endpoint, alpha, delta, trace


def another_round(model, data, ctx, completed, accepted=None):
    """Ported from MuJoCo 4.1.0 engine_solver.c: inertiaScale and mj_solPrimal, scalar Newton."""
    mass = data.M[:, 0]
    scale = 1 / np.maximum(mass, 1e-15)
    grad = (ctx.Ma - data.qfrc_smooth - ctx.qfrc_constraint)[:, 0]
    stiffness = np.where(np.abs(ctx.Jaref * data.efc_D) < data.efc_frictionloss, data.efc_D, 0)[:, 0]
    gradient = scale * np.abs(grad)
    decrement = np.maximum(0, 0.5 * scale * grad**2 / (mass + stiffness))
    tol = model.opt.tolerance
    remaining = np.full(grad.shape, completed < model.opt.iterations)
    if accepted is None:
        gap = 0.5 * scale * grad**2 / mass
        return remaining & ~((gradient < tol) & ((gap < tol) | (decrement < tol)))
    alpha, delta = accepted
    improvement = -scale * delta
    small_gain = (0 < improvement) & (improvement < tol)
    return remaining & (alpha != 0) & ~small_gain & (gradient >= tol) & (decrement >= tol)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_accepted_not_last(dtype, monkeypatch):
    inputs = friction_case(dtype)
    model, data, ctx = inputs
    endpoint, alpha, delta, trace = observe(inputs, monkeypatch)
    last = trace[-1]
    start = ctx.qacc.item()
    for step, change, expected_step in [(alpha, delta, dtype(1/3)), (last.alpha, last.cost, dtype(2/3))]:
        np.testing.assert_array_equal(step, np.array([expected_step], dtype=dtype), strict=True)
        travel = -expected_step
        assert start > 1/32 and abs(start + travel) > 1/32
        row_delta = abs(dtype(start) + travel) - dtype(start)
        if start + travel > 0:
            row_delta = travel
        expected_delta = 0.5 * travel**2 + row_delta
        np.testing.assert_array_equal(change, np.array([expected_delta], dtype=dtype), strict=True)
    assert_fields({'qacc': endpoint.qacc, 'efc_force': endpoint.efc_force},
                  {'qacc': [[start - 1/3]], 'efc_force': [[-1.]]}, 'solve_newton@validation', dtype=dtype)
    for change, expected in [(delta, True), (last.cost, False)]:
        decision = another_round(model, data, endpoint, 1, (alpha, change))
        np.testing.assert_array_equal(decision, [expected], strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_no_previous_search_is_not_rejection(dtype):
    model, data, ctx = friction_case(dtype)
    np.testing.assert_array_equal(another_round(model, data, ctx, 0), [True], strict=True)
    rejected, alpha, delta = public.linesearch_result(model, data, replace(ctx, search=np.zeros_like(ctx.search)))
    np.testing.assert_array_equal(alpha, np.zeros_like(ctx.cost), strict=True)
    np.testing.assert_array_equal(delta, np.zeros_like(ctx.cost), strict=True)
    np.testing.assert_array_equal(another_round(model, data, rejected, 0, (alpha, delta)), [False], strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_equal_absolute_costs(dtype):
    model, data, ctx = friction_case(dtype)
    data = data.replace(efc_aref=np.full_like(data.efc_aref, -(2.**56)))
    start = replace(init_context(model, data, ctx.qacc), search=ctx.search)
    endpoint, alpha, delta = public.linesearch_result(model, data, start)
    np.testing.assert_array_equal(endpoint.cost, start.cost, strict=True)
    np.testing.assert_array_equal(alpha, np.ones_like(start.cost), strict=True)
    np.testing.assert_array_equal(delta, 0.5 * alpha**2 - alpha, strict=True)
