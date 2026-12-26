# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: first humanoid search direction.
"""Check the isolated mass polynomial along the first humanoid Newton direction."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton_directions.newton_initial_limit_direction.reference import newton_initial_limit_direction
from neuron_sim.solver.linesearch.search_mass_delta import search_mass_delta
from neuron_sim.solver.linesearch.search_mass_derivatives import search_mass_derivatives
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.linesearch.solver_linesearch.reference import _prepare
from neuron_sim.primitives.support.reference import full_m, mul_m
from tests.support.cases.humanoid_contact_trace import HUMANOID, INTEGRATION, record


@pytest.fixture(scope='module', params=[np.float64, np.float32])
def first_step(request):
    dtype = request.param
    recipe, = (case for case in HUMANOID if case.solver == mujoco.mjtSolver.mjSOL_NEWTON)
    initial, trace = record(recipe, dtype)
    mjm, source = initial.restore()
    reference, = testing.staged(mjm, [source], 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    before = mujoco.MjData(mjm)
    mujoco.mj_setState(mjm, before, initial.state.astype(np.float64), INTEGRATION)
    mujoco.mj_fwdKinematics(mjm, before)
    mujoco.mj_makeM(mjm, before)
    mujoco.mj_factorM(mjm, before)
    assert before.ncon == before.nefc == 0 and trace.active_geom_pairs
    model = loader.put_model(mjm).cast(dtype)
    inputs = loader.put_data(mjm, [before], model, dtype).replace(
        qfrc_smooth=reference.qfrc_smooth[None].astype(dtype), qacc_smooth=reference.qacc_smooth[None].astype(dtype))
    contacts = run_segment(model, inputs, 'contact_assemble', device='reference')
    rows = run_segment(model, contacts, 'constraint_assemble', device='reference')
    selected = newton_initial_limit_direction(model, rows)
    ctx = init_context(model, rows, selected.qacc)
    active = rows.efc_active[0] & ctx.active[0]
    assert np.any(active & (rows.efc_type[0] == mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL))
    jac = rows.efc_J[0, active]
    mass = full_m(model, rows)
    direction = newton_direction(mass + jac.T @ (rows.efc_D[0, active, None] * jac), selected.grad)
    assert (direction * selected.grad).sum() < 0

    raw = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, reference, raw)
    offset = selected.qacc[0].astype(np.float64) - rows.qacc_smooth[0].astype(np.float64)
    velocity = direction[0].astype(np.float64)
    linear = velocity @ raw @ offset
    curvature = velocity @ raw @ velocity
    assert linear != 0 and curvature > 0
    return model, rows, ctx, mass, direction, linear, curvature


@pytest.mark.parametrize('step', [0., 0.5, -0.5], ids=['zero', 'positive', 'negative'])
@pytest.mark.parametrize('sign', [1, -1], ids=['forward', 'reverse'])
def test_first_mass_polynomial(first_step, step, sign):
    model, rows, ctx, mass, direction, linear, curvature = first_step
    search = sign * direction
    alpha = np.full_like(ctx.cost, step)
    evaluate, _ = _prepare(model, rows, replace(ctx, search=search), mul_m(model, rows, search),
                           np.zeros_like(ctx.Jaref))
    point = evaluate(alpha)
    args = mass, ctx.qacc - rows.qacc_smooth, search, alpha
    expected = np.array([step * sign * linear + 0.5 * step**2 * curvature, sign * linear + step * curvature, curvature])
    for cost, slope, bend in [(point.cost, point.deriv_0, point.deriv_1),
                              (search_mass_delta(*args), *search_mass_derivatives(*args))]:
        if step == 0:
            assert cost.item() == 0 and np.sign(slope.item()) == np.sign(sign * linear)
        testing.assert_fields({'solver_cost': np.stack([cost, slope, bend])}, {'solver_cost': expected[:, None]},
                              'solve_newton@training', 'humanoid', alpha.dtype)
