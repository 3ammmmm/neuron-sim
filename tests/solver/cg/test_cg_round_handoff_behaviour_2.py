"""Rebuild round two from a committed float32 CG endpoint, not a search probe."""

from copy import copy
from dataclasses import dataclass, replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, loader
from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from neuron_sim.solver.cg.cg_apply_step import apply_step
from neuron_sim.solver.cg.cg_next_search_input import cg_next_search_input
from neuron_sim.solver.cg.cg_restart_select import cg_restart_select
from neuron_sim.solver.cg.cg_search_direction import cg_search_direction
from neuron_sim.solver.core.solver_common.reference import update_constraint
from neuron_sim.primitives.support.reference import mul_m
from tests.runtime.test_launcher_behaviour import CG, _before_constraint, metrics, mjref
from tests.solver.cg.test_humanoid_cg_exit import _entry


@dataclass(frozen=True)
class Batch:
    name: str
    mjm: mujoco.MjModel
    sources: tuple
    model: object
    data: object
    slots: np.ndarray
    key: str


def build_batch(name, mixed=False):
    mode = 'validation' if mixed else 'training'
    if name == 'boxstack':
        mjm, original = _before_constraint(mode, 0.)
        mjm = mjref.round_model_f32(mjm)
        mjref.round_data_f32(original)
        fraction, tolerance = .015, 1.9
    else:
        mjm, original = _entry(mode, np.float32)
        fraction, tolerance = -.01, 90.
    mjm.opt.iterations = 2
    if mixed:
        mjm.opt.tolerance = tolerance
    alternate = copy(original)
    residual = mjref.efc_J_dense(mjm, alternate) @ alternate.qacc_smooth - alternate.efc_aref
    mujoco.mj_constraintUpdate(mjm, alternate, residual, None)
    response = np.empty((1, mjm.nv))
    mujoco.mj_solveM(mjm, alternate, response, alternate.qfrc_constraint[None])
    alternate.qacc_warmstart[:] = alternate.qacc_smooth + fraction * response[0]
    sources = (original, alternate)
    for source in sources:
        mjref.round_data_f32(source)
        mjref.scrub(source, CG.scrub)
        source.solver_niter[:] = 0
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, list(sources), model, np.float32)
    layout = layout_constraint.make_constraint_layout(model)
    slots = layout_constraint._destinations(mjm, original, model, layout)
    assert slots.size == original.nefc > 0
    for env, source in enumerate(sources):
        np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(data.efc_active[env]))
        np.testing.assert_array_equal(data.efc_J[env, slots], mjref.efc_J_dense(mjm, source).astype(np.float32))
    return Batch(name, mjm, sources, model, data, slots, f'solve_cg@{mode}')


@dataclass(frozen=True)
class Handoff:
    history: solve_cg.CGContext
    committed: solve_cg.CGContext
    restart: np.ndarray
    next_active: np.ndarray
    Jv: np.ndarray


def rebuild(batch, history, endpoint):
    data = batch.data
    force = np.einsum('erv,er->ev', data.efc_J, np.where(data.efc_active, endpoint.efc_force, 0))
    grad = endpoint.Ma - data.qfrc_smooth - force
    mgrad = _chol.solve(history.lower, grad)
    curvature = (history.search * (grad - history.grad)).sum(axis=1)
    restart = curvature < mujoco.mjMINVAL
    beta, ordinary = cg_search_direction(grad, history.grad, mgrad, history.Mgrad, history.search)
    np.testing.assert_array_equal(beta[restart], 0)
    ordinary = np.where(restart[:, None], np.nan, ordinary)
    search = cg_restart_select(restart, mgrad, ordinary)
    slope = cg_next_search_input(data.efc_J, data.efc_active, history.search, restart, mgrad, ordinary)
    committed = replace(endpoint, qfrc_constraint=force, grad=grad, Mgrad=mgrad, search=search)
    tolerance = batch.model.opt.tolerance
    gain = endpoint.improvement * history.scale
    active = (endpoint.alpha != 0) & (np.linalg.norm(grad, axis=1) * history.scale >= tolerance)
    active &= ~((gain > 0) & (gain < tolerance)) & (batch.model.opt.iterations > 1)
    return Handoff(history, committed, restart, active, slope)


def _passed(results):
    assert results and all(row.ok for row in results), [row.line() for row in results if not row.ok]


def _direction(batch, handoff, env):
    start, end = handoff.history, handoff.committed
    return metrics.check_cg_direction(
        batch.mjm, batch.sources[env], start.qacc[env], start.search[env], start.grad[env], start.Mgrad[env],
        end.alpha[env], batch.key, metrics.Tolerances.load(), model=batch.name, Ma0=start.Ma[env],
        Jaref0=start.Jaref[env, batch.slots], grad=end.grad[env], Mgrad=end.Mgrad[env], search=end.search[env],
        Jv=handoff.Jv[env, batch.slots])


def _check(batch, start, end, natural=True):
    handoff = rebuild(batch, start, end)
    assert np.all(end.alpha > 0) and end.search.dtype == np.float32
    for field in ('qfrc_constraint', 'grad', 'Mgrad', 'search'):
        np.testing.assert_array_equal(getattr(end, field), getattr(handoff.committed, field), strict=True)
    np.testing.assert_array_equal(handoff.next_active, ~solve_cg._converged(batch.model, end))
    np.testing.assert_array_equal(handoff.Jv[~batch.data.efc_active], 0)
    for env, source in enumerate(batch.sources):
        if natural:
            _passed(metrics.check_line_search(batch.mjm, source, start.qacc[env], start.search[env], end.alpha[env],
                                              end.improvement[env], batch.key, metrics.Tolerances.load(),
                                              model=batch.name))
        _passed(metrics.check_line_update(
            batch.mjm, source, start.qacc[env], start.search[env], end.alpha[env], level='float32',
            Ma0=start.Ma[env], Jaref0=start.Jaref[env, batch.slots], qacc=end.qacc[env], Ma=end.Ma[env],
            Jaref=end.Jaref[env, batch.slots]))
        reference = copy(source)
        mujoco.mj_constraintUpdate(batch.mjm, reference, end.Jaref[env, batch.slots].astype(float), None)
        np.testing.assert_array_equal(end.efc_force[env, batch.slots], reference.efc_force.astype(np.float32))
        results = _direction(batch, handoff, env)
        assert len(results) == 4
        _passed(results)
    return handoff


@pytest.fixture(params=['boxstack', 'humanoid'])
def batch(request):
    return build_batch(request.param)


def test_first_to_second(batch):
    start = solve_cg.init(batch.model, batch.data)
    warm = np.array([False, True]) if batch.name == 'boxstack' else np.array([True, False])
    expected = np.where(warm[:, None], batch.data.qacc_warmstart, batch.data.qacc_smooth)
    np.testing.assert_array_equal(start.qacc, expected)
    for env, source in enumerate(batch.sources):
        _passed(metrics.check_cg_direction(batch.mjm, source, expected[env], None, None, None, 0, batch.key,
                                           metrics.Tolerances.load(), model=batch.name, grad=start.grad[env],
                                           Mgrad=start.Mgrad[env], search=start.search[env]))
    end = solve_cg.iteration(batch.model, batch.data, start)
    handoff = _check(batch, start, end)
    assert handoff.next_active.all() and not handoff.restart.any()
    assert (end.search != -end.Mgrad).any(axis=1).all()
    second = solve_cg.iteration(batch.model, batch.data, handoff.committed)
    assert np.all(second.alpha > 0)
    for env, source in enumerate(batch.sources):
        _passed(metrics.check_solve(batch.mjm, source, batch.key, metrics.Tolerances.load(), model=batch.name,
                                    qacc=second.qacc[env], qfrc_constraint=second.qfrc_constraint[env],
                                    efc_force=second.efc_force[env, batch.slots]))


@pytest.mark.parametrize('change', ['step', 'response'])
def test_selected_endpoint(batch, change, monkeypatch):
    start = solve_cg.init(batch.model, batch.data)
    trial = solve_cg.iteration(batch.model, batch.data, start)
    alpha = trial.alpha.copy()
    alpha[0] *= .25
    data = batch.data
    slope = np.einsum('erv,ev->er', data.efc_J, start.search)
    qacc, jar = apply_step(start.qacc, start.Jaref, start.search, slope, alpha)
    mass = start.Ma + alpha[:, None] * mul_m(batch.model, data, start.search)
    point = replace(start, qacc=qacc, Jaref=jar, Ma=mass)
    quarter = update_constraint(batch.model, data, point)
    selected, baseline = quarter, start
    if change == 'response':
        weights = data.efc_D.copy()
        weights[0] *= 4
        batch.sources[0].efc_D[:] *= 4
        response_data = data.replace(efc_D=weights)
        selected = update_constraint(batch.model, response_data, point)
        baseline = update_constraint(batch.model, response_data, start)
    stale = trial if change == 'step' else quarter
    assert np.any(stale.efc_force[0] != selected.efc_force[0])
    delta = -trial.improvement.copy()
    delta[0] = selected.cost[0] - baseline.cost[0]
    assert np.all(delta < 0)
    selected = replace(selected, grad=trial.grad, Mgrad=trial.Mgrad, search=trial.search)
    monkeypatch.setattr(solve_cg, 'linesearch_result', lambda *_: (selected, alpha, delta))
    end = solve_cg.iteration(batch.model, data, start)
    np.testing.assert_array_equal(end.alpha, alpha)
    np.testing.assert_array_equal(end.improvement, -delta)
    handoff = _check(batch, start, end, natural=False)
    np.testing.assert_array_equal(handoff.restart, [change == 'response', False])
    assert handoff.next_active.all()
    np.testing.assert_array_equal(end.search[1], trial.search[1])
    wrong = rebuild(batch, start, replace(end, efc_force=stale.efc_force))
    assert any(not row.ok and row.field == 'cg:grad' for row in _direction(batch, wrong, 0))


@pytest.mark.parametrize('fault', ['old_grad', 'wrong_history'])
def test_reject_stale_history(batch, fault):
    start = solve_cg.init(batch.model, batch.data)
    end = solve_cg.iteration(batch.model, batch.data, start)
    handoff = _check(batch, start, end)
    if fault == 'old_grad':
        bad = replace(handoff, committed=replace(end, grad=start.grad))
        field = 'cg:grad'
    else:
        wrong = rebuild(batch, replace(start, search=start.search[::-1]), end)
        bad = replace(wrong, history=start)
        field = 'cg:search'
    assert any(not row.ok and row.field == field for row in _direction(batch, bad, 0))


@pytest.mark.parametrize('name', ['boxstack', 'humanoid'])
def test_mixed_stop(name, monkeypatch):
    batch = build_batch(name, mixed=True)
    rounds = []
    iteration = solve_cg.iteration

    def capture(model, data, context):
        result = iteration(model, data, context)
        rounds.append((context, result))
        return result

    monkeypatch.setattr(solve_cg, 'iteration', capture)
    result = solve_cg.run(batch.model, batch.data)
    (start, first), (second_input, second) = rounds
    handoff = _check(batch, start, first)
    assert handoff.next_active.sum() == 1
    for field in ('qacc', 'Ma', 'Jaref', 'efc_force', 'grad', 'Mgrad', 'search'):
        np.testing.assert_array_equal(getattr(second_input, field), getattr(handoff.committed, field))
    for field in ('qacc', 'qfrc_constraint', 'efc_force'):
        retained, candidate = getattr(first, field), getattr(second, field)
        assert np.any(retained != candidate, axis=1).all()
        expected = np.where(handoff.next_active[:, None], candidate, retained)
        np.testing.assert_array_equal(getattr(result, field), expected)
