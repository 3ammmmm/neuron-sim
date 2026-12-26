# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: isolate accepted contact rows.
"""Rebuild the contact part of MuJoCo 4.1.0 engine_solver.c's Newton Hessian after PrimalSearch."""

from copy import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton_directions.newton_initial_limit_direction.reference import newton_initial_limit_direction
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.support.cases.accepted_budget_witness import BudgetWitness, Endpoint
from tests.support.cases.humanoid_contact_trace import HUMANOID, record
from tests.solver.linesearch.test_humanoid_newton_row_rate import first_round as first_round
from tests.solver.core.test_newton_initial_choice import _candidate_cost
from tests.solver.linesearch.test_newton_linesearch_budget import Point
from tests.solver.core.test_newton_pyramidal_curvature import c_probe
from tests.scenarios.test_newton_search_budget_reset import first_ports

PYRAMID = mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL
QUADRATIC = mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
SOLVE = 'solve_newton@training'


def _search(mjm, source, start, search, budget, monkeypatch):
    from tests.support.mujoco_reference import solver32

    problem = solver32.Problem(mjm, source, start.dtype)
    line = solver32.Line(problem, start, problem.M @ start, problem.J @ start - problem.aref, search)
    evaluate = line.eval
    sample, entries = copy(source), []

    def observe(alpha):
        alpha = start.dtype.type(alpha)
        values = evaluate(alpha)
        qacc = start + alpha * search
        cost = _candidate_cost(mjm, sample, qacc.astype(np.float64))
        entries.append(Endpoint('evaluate', Point(alpha, *values), qacc, sample.efc_force.copy(), cost))
        return values

    monkeypatch.setattr(line, 'eval', observe)
    alpha, _, _ = solver32.line_search(line, mjm.opt.tolerance * mjm.opt.ls_tolerance, budget, problem.scale)
    assert len(entries) == line.neval == budget
    accepted, = (entry for entry in entries if entry.probe.alpha == alpha)
    return BudgetWitness(mjm, source, search, tuple(entries), entries[0], accepted)


def _block(rows, mask):
    jac = rows.efc_J[0, mask]
    return jac.T @ (rows.efc_D[0, mask, None] * jac)


def _check_block(block, reference):
    testing.assert_fields({'qfrc_constraint': -block}, {'qfrc_constraint': -reference}, SOLVE, 'humanoid', block.dtype)


@pytest.mark.parametrize('budget', [2, 3])
def test_accepted_contact_curvature(first_round, budget, monkeypatch, record_property):
    from tests.support.mujoco_reference import mjref

    rows, direction, slots, _ = first_round
    dtype = direction.dtype
    recipe, = (case for case in HUMANOID if case.solver == mujoco.mjtSolver.mjSOL_NEWTON)
    initial, trace = record(recipe, dtype)
    mjm, source = initial.restore()
    source, = testing.staged(mjm, [source], 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    assert trace.active_geom_pairs and mjm.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    model = loader.put_model(mjm).cast(dtype)
    start = newton_initial_limit_direction(model, rows).qacc[0]
    mjm.opt.iterations, mjm.opt.ls_iterations = 1, budget
    witness = _search(mjm, source, start, direction[0], budget, monkeypatch)
    ports = first_ports(witness, budget + 1)
    adopted = ports.source_index[0]
    last = np.flatnonzero(ports.done_before[0] == 0)[-1]
    assert witness.evaluations[adopted] is witness.accepted and witness.evaluations[last] is witness.last_trial
    assert ports.trial_alpha.dtype == dtype and (adopted != last) == (budget == 2)
    record_property('adopted_index', int(adopted))
    record_property('last_trial_index', int(last))
    solved, = testing.staged(mjm, [source], 'mj_fwdConstraint')
    testing.assert_fields({'qacc': witness.accepted.qacc}, {'qacc': solved.qacc}, SOLVE, 'humanoid', dtype)

    expected_mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, expected_mass)
    testing.assert_fields({'M': mass_base(model, rows)[0]}, {'M': expected_mass}, 'crb', 'humanoid', dtype)
    contact = rows.efc_active[0] & (rows.efc_type[0] == PYRAMID)
    indices = np.flatnonzero(source.efc_type == PYRAMID)
    np.testing.assert_array_equal(np.sort(slots[indices]), np.flatnonzero(contact))
    jac = mjref.efc_J_dense(mjm, source)

    def at(index, endpoint):
        qacc = start + ports.trial_alpha[0, index] * direction[0]
        np.testing.assert_array_equal(qacc, endpoint.qacc)
        ctx = init_context(model, rows, qacc[None])
        probe, _ = c_probe(mjm, source, endpoint.qacc.astype(np.float64))
        active = probe.efc_state[indices] == QUADRATIC
        testing.assert_fields({'efc_state': ctx.active[0, slots[indices]]}, {'efc_state': active},
                              SOLVE, 'humanoid', dtype)
        reference = np.zeros_like(expected_mass)
        for row in indices[active]:
            reference += probe.efc_D[row] * np.outer(jac[row], jac[row])
        mask = contact & ctx.active[0]
        block = _block(rows, mask)
        _check_block(block, reference)
        return block, reference, mask

    accepted, reference, mask = at(adopted, witness.accepted)
    trial, last_reference, last_mask = at(last, witness.last_trial)
    changed = not np.array_equal(accepted, trial)
    assert changed == (not np.array_equal(reference, last_reference))
    record_property('adopted_vs_last_curvature_changed', changed)
    record_property('quadratic_edges_adopted_last', (int(mask.sum()), int(last_mask.sum())))
    record_property('max_abs_block_difference', float(np.max(np.abs(accepted - trial))))
    assert mask.any() and reference.any()
    owner = rows.efc_id[0, np.flatnonzero(mask)[0]]
    omitted = _block(rows, mask & (rows.efc_id[0] != owner))
    with pytest.raises(AssertionError, match='^qfrc_constraint: .* > '):
        _check_block(omitted, reference)
