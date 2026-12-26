# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: first humanoid search direction.
"""Project the initial limit direction onto the assembled rows before line search."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.newton_directions.newton_initial_limit_direction.reference import newton_initial_limit_direction
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.support.cases.humanoid_contact_trace import HUMANOID, INTEGRATION
from tests.support.cases.cases import rebuild
from tests.runtime.test_humanoid_entry_residual import _keys
from tests.solver.linesearch.test_search_row_slope import jac_vec


@pytest.fixture(params=[np.float64, np.float32])
def first_round(request, monkeypatch):
    from tests.support.mujoco_reference import mjref

    dtype = request.param
    recipe, = (case for case in HUMANOID if case.solver == mujoco.mjtSolver.mjSOL_NEWTON)
    mjm, source = rebuild(recipe)
    state = np.empty(mujoco.mj_stateSize(mjm, INTEGRATION))
    mujoco.mj_getState(mjm, source, state, INTEGRATION)
    before = mujoco.MjData(mjm)
    mujoco.mj_setState(mjm, before, state.astype(dtype).astype(np.float64), INTEGRATION)
    reference, = testing.staged(mjm, [before], 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation',
                                'mj_fwdAcceleration')
    mujoco.mj_fwdKinematics(mjm, before)
    mujoco.mj_makeM(mjm, before)
    mujoco.mj_factorM(mjm, before)
    assert before.ncon == before.nefc == 0 and (reference.contact.efc_address >= 0).any()
    model = loader.put_model(mjm).cast(dtype)
    inputs = loader.put_data(mjm, [before], model, dtype).replace(
        qfrc_smooth=reference.qfrc_smooth[None].astype(dtype), qacc_smooth=reference.qacc_smooth[None].astype(dtype))
    contacts = run_segment(model, inputs, 'contact_assemble', device='reference')
    rows = run_segment(model, contacts, 'constraint_assemble', device='reference')
    selected = newton_initial_limit_direction(model, rows)
    ctx = init_context(model, rows, selected.qacc)
    grad = newton_generalized_gradient(model, rows, selected.qacc, ctx.efc_force).grad
    active = rows.efc_active[0] & ctx.active[0]
    jac = rows.efc_J[0, active]
    curvature = jac.T @ (rows.efc_D[0, active, None] * jac)
    direction = newton_direction(mass_base(model, rows) + curvature, grad)

    expected = _keys(range(reference.nefc), reference.efc_type, reference.efc_id, reference.contact.geom,
                     reference.contact.efc_address, mjref.efc_J_dense(mjm, reference), mjm.jnt_dofadr)
    actual = _keys(np.flatnonzero(rows.efc_active[0]), rows.efc_type[0], rows.efc_id[0], rows.contact_geom[0],
                   layout_constraint.make_constraint_layout(model).contact_efc_address, rows.efc_J[0], model.jnt_dofadr)
    assert actual.keys() == expected.keys()
    slots = np.array([actual[key] for key in expected])
    return rows, direction, slots, jac_vec(mjm, reference, direction[0])


def _check(actual, expected):
    testing.assert_fields({'Jaref': actual}, {'Jaref': expected}, 'solve_newton@training', 'humanoid', actual.dtype)


def test_row_rates(first_round):
    rows, direction, slots, expected = first_round
    rates = search_row_slope(rows.efc_J, rows.efc_active, direction)
    assert rates.shape == rows.efc_active.shape and rates.dtype == direction.dtype
    np.testing.assert_array_equal(rates[~rows.efc_active], 0)
    _check(rates[0, slots], expected)


def test_reversed_direction(first_round):
    rows, direction, slots, expected = first_round
    witness = np.argmax(np.abs(expected))
    assert expected[witness] != 0
    rates = search_row_slope(rows.efc_J, rows.efc_active, -direction)
    _check(rates[0, slots], -expected)
    with pytest.raises(AssertionError, match='Jaref:'):
        _check(rates[0, slots[witness]], expected[witness])


def test_swapped_row_sources(first_round):
    rows, direction, slots, expected = first_round
    nonzero = np.flatnonzero(expected)
    low, high = nonzero[[np.argmin(expected[nonzero]), np.argmax(expected[nonzero])]]
    assert expected[low] < expected[high]
    swapped = rows.efc_J.copy()
    swapped[0, slots[[low, high]]] = rows.efc_J[0, slots[[high, low]]]
    rates = search_row_slope(swapped, rows.efc_active, direction)
    with pytest.raises(AssertionError, match='Jaref:'):
        _check(rates[0, slots], expected)
