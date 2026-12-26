# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: accepted mixed-row update.
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton.newton_commit_point.reference import newton_commit_point
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_equality_curvature.reference import equality_curvature
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.linesearch.solver_linesearch.reference import linesearch_result
from tests.support.cases.accepted_budget_witness import accepted_budget_witness
from tests.primitives.test_chol import check_residual
from tests.solver.linesearch.test_newton_linesearch_budget import observe
from tests.solver.core.test_newton_pyramidal_curvature import c_probe
from tests.solver.newton.test_newton_equality_pyramid_direction_reference import KEY, reference
from tests.solver.newton.test_newton_equality_pyramid_direction_reference import assembled as assembled

PATHS = [
    ((64, 2, -4), (-1, 0, 0)),
    ((-80, 32, -4), (1, 0, 0)),
    ((2, -48, -2), (0, 1, 0)),
    ((24, 96, 0), (0, -1, 0)),
    ((64, 42, -4), (-1, -1, 0)),
]


def endpoints(model, data, start, search, monkeypatch):
    ctx = replace(init_context(model, data, start), search=search)
    trace, alpha, delta = observe((model, data, ctx), monkeypatch)
    steps = [step for _, _, step in trace]
    assert steps[0] == 0 and alpha in steps[1:] and alpha != steps[1] / 2 and delta < 0
    return alpha, steps[1] / 2


def mujoco_reference(mjm, source, point):
    point = point.astype(np.float64)
    probe, _ = c_probe(mjm, source, point)
    active = probe.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    assert active[:source.ne].all()
    mass, equality, pyramid, grad = reference(mjm, probe, point)
    assert np.any((equality.diagonal() > 0) & (pyramid.diagonal() > 0))
    return probe, active, mass + equality + pyramid, grad


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('lanes', [(0,), (1,), (2,), (3,), (4,), (3, 0, 4, 2, 1, 0, 3)],
                         ids=['x+', 'x-', 'y-', 'y+', 'diagonal', 'mixed'])
def test_next_direction(assembled, dtype, lanes, monkeypatch):
    mjm, source = assembled
    monkeypatch.setattr(mjm.opt, 'ls_iterations', 3)
    model = loader.put_model(mjm).cast(dtype)
    single = loader.put_data(mjm, [source], model, dtype)
    data = loader.put_data(mjm, [source] * len(lanes), model, dtype)
    start = np.zeros((len(lanes), mjm.nv), dtype)
    search = np.zeros_like(start)
    start[:, :3], search[:, :3] = zip(*(PATHS[index] for index in lanes), strict=True)
    records = [endpoints(model, single, acc[None], direction[None], monkeypatch)
               for acc, direction in zip(start, search, strict=True)]
    selected, last = np.array(records, dtype).T
    expected = start + selected[:, None] * search
    trial = start + last[:, None] * search
    ctx = replace(init_context(model, data, start), search=search)
    refreshed, alpha, _ = linesearch_result(model, data, ctx)
    accepted = check_next(assembled, model, data, start, search, alpha, expected, trial, monkeypatch)
    np.testing.assert_array_equal(refreshed.active, accepted.active)
    testing.assert_fields({'qacc': refreshed.qacc, 'efc_force': refreshed.efc_force},
                          {'qacc': accepted.qacc, 'efc_force': accepted.efc_force}, KEY, dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_opposite_edges_replay(assembled, dtype, monkeypatch):
    record = accepted_budget_witness(4)
    mjm, source = assembled
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)

    def project(endpoint):
        return np.array([[96 * endpoint.qacc.item() - 16, 2, -4, 0, 0, 0]], dtype)

    start, expected, trial = map(project, (record.start, record.accepted, record.last_trial))
    search = np.zeros_like(start)
    search[0, 0] = 96 * record.search.item()
    alpha = np.array([record.accepted.probe.alpha], dtype)
    assert not np.array_equal(mujoco_reference(mjm, source, start[0])[1], mujoco_reference(mjm, source, trial[0])[1])
    check_next(assembled, model, data, start, search, alpha, expected, trial, monkeypatch)


def check_next(assembled, model, data, start, search, alpha, expected, trial, monkeypatch):
    from tests.support.mujoco_reference import metrics

    mjm, source = assembled
    dtype = start.dtype
    stale = data.replace(efc_force=init_context(model, data, trial).efc_force)
    point = newton_commit_point(model, stale, start, search, alpha)
    accepted = init_context(model, stale, point.qacc)
    grad = newton_generalized_gradient(model, stale, *point).grad
    eq, edges = slice(None, source.ne), slice(source.ne, source.nefc)
    base = equality_curvature(mass_base(model, stale), data.efc_J[:, eq], data.efc_D[:, eq], accepted.active[:, eq])
    jac = data.efc_J[:, edges]
    weights = np.where(accepted.active[:, edges], data.efc_D[:, edges], 0)
    system = base + jac.swapaxes(1, 2) @ (weights[..., None] * jac)
    direction = newton_direction(system, grad)
    assert grad.dtype == direction.dtype == system.dtype == dtype
    level = start.dtype.name
    check_residual(system, direction[..., None], -grad[..., None], level)
    tols = metrics.Tolerances.load()
    for lane, acc in enumerate(expected):
        probe, active, hessian, gradient = mujoco_reference(mjm, source, acc)
        testing.assert_fields({'qacc': point.qacc[lane], 'efc_force': point.efc_force[lane]},
                              {'qacc': acc, 'efc_force': probe.efc_force}, KEY, dtype=dtype)
        np.testing.assert_array_equal(accepted.active[lane], active)
        testing.assert_fields({'qfrc_smooth': system[lane].T}, {'qfrc_smooth': hessian.T}, 'acceleration', dtype=dtype)
        if dtype == np.float64:
            dense = np.linalg.solve(hessian, -gradient)
            testing.assert_fields({'qacc': direction[lane]}, {'qacc': dense}, KEY, dtype=dtype)
        args = mjm, source, point.qacc[lane], KEY, tols, level
        scores = metrics.check_newton_direction(*args, search=direction[lane], grad=grad[lane])
        assert all(score.ok for score in scores), [score.line() for score in scores]
        assert direction[lane] @ grad[lane] < 0
        for wrong in (start[lane], trial[lane]):
            _, old_active, old_hessian, old_grad = mujoco_reference(mjm, source, wrong)
            changed = (active[edges] != old_active[edges]).reshape(-1, 2)
            assert np.any(changed.sum(axis=1) == 1)
            for matrix, rhs in ((old_hessian, old_grad), (old_hessian, gradient), (hessian, old_grad)):
                stale_direction = np.linalg.solve(matrix, -rhs)
                score, = metrics.check_newton_direction(*args, search=stale_direction)
                assert not score.ok, score.line()
    return accepted
