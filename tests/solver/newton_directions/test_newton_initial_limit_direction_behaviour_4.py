# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
"""Replay the finite-budget Newton handoff through the commit-point kernel and the Euler kernel."""

from copy import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.integrate_euler import reference as reference_euler
from neuron_sim.solver.newton_directions.newton_initial_limit_direction.reference import newton_initial_limit_direction
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.support.cases.humanoid_contact_trace import HUMANOID, record
from tests.solver.linesearch.test_humanoid_newton_row_rate import first_round as first_round
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.newton.test_newton_commit_point import run as run_commit


def _trajectory(first_round, budget, monkeypatch):
    from tests.support.mujoco_reference import solver32

    rows, direction, _, _ = first_round
    recipe, = (case for case in HUMANOID if case.solver == mujoco.mjtSolver.mjSOL_NEWTON)
    initial, trace = record(recipe, rows.dtype)
    mjm, source = initial.restore()
    assert trace.active_geom_pairs and source.nefc == trace.nefc
    mjm.opt.iterations, mjm.opt.ls_iterations = 1, budget
    source, = testing.staged(mjm, [source], 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    model = loader.put_model(mjm).cast(rows.dtype)
    start = newton_initial_limit_direction(model, rows).qacc[0]
    search = direction[0]
    problem = solver32.Problem(mjm, source, rows.dtype)
    line = solver32.Line(problem, start, problem.M @ start, problem.J @ start - problem.aref, search)
    evaluate = line.eval
    steps, accelerations, forces = [], [], []

    def observe(alpha):
        values = evaluate(alpha)
        qacc = start + alpha * search
        steps.append(alpha)
        accelerations.append(qacc)
        forces.append(init_context(model, rows, qacc[None]).efc_force[0])
        return values

    monkeypatch.setattr(line, 'eval', observe)
    alpha, _, _ = solver32.line_search(line, mjm.opt.tolerance * mjm.opt.ls_tolerance, budget, problem.scale)
    assert len(steps) == line.neval == budget and steps[0] == 0
    selected, = (index for index, step in enumerate(steps) if step == alpha)
    assert (selected == 0) == (budget == 2)
    solved, = testing.staged(mjm, [source], 'mj_fwdConstraint')
    return mjm, model, source, solved, (selected, accelerations, forces), start + alpha * search


def _reference(mjm, solved, qacc):
    state = copy(solved)
    state.qacc[:] = qacc
    mujoco.mj_Euler(mjm, state)
    return state


def _check(name, actual, reference):
    expected = np.broadcast_to(reference, actual.shape)
    segment = 'solve_newton@training' if name == 'qacc' else 'integrate_euler'
    testing.assert_fields({name: actual}, {name: expected}, segment, 'humanoid', np.float32)


@pytest.mark.parametrize('first_round', [np.float32], indirect=True, ids=['float32'])
@pytest.mark.parametrize('budget,count', [(2, 1), (3, 7), (3, 129)])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_commit_to_euler(first_round, budget, count, level, monkeypatch, tmp_path, record_property):
    from neuron_sim.solver.newton.newton_commit_point import kernel as commit
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler

    mjm, model, source, solved, records, accepted = _trajectory(first_round, budget, monkeypatch)
    group = (count + 127) // 128
    banks = tuple(np.repeat(np.asarray(field)[None], count, axis=0) for field in records)
    committed = run_commit(commit.build(model, group), banks, level, tmp_path / 'commit')['qacc']
    assert committed.shape == (count, model.nv)
    _check('qacc', committed, accepted)
    _check('qacc', committed, solved.qacc)

    data = loader.put_data(mjm, [source] * count, model, np.float32)
    kernel = integrate_euler.build(model, group)
    handoff = data.replace(qacc=committed)
    if level == 'nki':
        with _testing.simulator_only():
            result = kernel.simulate(handoff)
        fields = {name: getattr(result, name) for name in ('qvel', 'qpos')}
    else:
        args, = kernel.batches(handoff)
        outputs, _, _ = compile_program(kernel, args, tmp_path / 'euler')
        fields = {name: value.reshape(128 * group, -1)[:count] for name, value in
                  zip(kernel.output_names, outputs, strict=True) if name in ('qvel', 'qpos')}

    reference = _reference(mjm, solved, accepted)
    numpy_ref = reference_euler.run(model, data.replace(qacc=np.broadcast_to(accepted, committed.shape)))
    for name in ('qvel', 'qpos'):
        _check(name, fields[name], getattr(reference, name))
        _check(name, fields[name], getattr(numpy_ref, name))
        record_property(name + '_max_abs_vs_C', float(np.max(np.abs(fields[name] - getattr(reference, name)))))
    record_property('qacc_max_abs_vs_C', float(np.max(np.abs(committed - solved.qacc))))

    increment = np.empty((1, mjm.nv))
    mujoco.mj_solveM(mjm, solved, increment, solved.qfrc_constraint[None])
    backsolve = (solved.qacc_smooth + increment[0]).astype(np.float32)
    alternate = _reference(mjm, solved, backsolve)
    with pytest.raises(AssertionError, match='^qvel: .* > '):
        _check('qvel', reference.qvel[None].astype(np.float32), alternate.qvel)
    with pytest.raises(AssertionError, match='^qacc: .* > '):
        _check('qacc', committed, backsolve)
    with pytest.raises(AssertionError, match='^qvel: .* > '):
        _check('qvel', fields['qvel'], alternate.qvel)
