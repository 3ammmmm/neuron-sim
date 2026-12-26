import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.newton.newton_commit_point.reference import newton_commit_point
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_ls_budget_exit_index import launch
from tests.solver.newton.test_newton_commit_point import run
from tests.support import fixtures as testing
from tests.support.cases.accepted_budget_witness import accepted_budget_witness


def replay(count, level, folder):
    from neuron_sim.solver.linesearch import accepted_trace_record as trace

    cases = [accepted_budget_witness(budget) for budget in (4, 2, 3)]
    model = loader.put_model(cases[0].mjm).cast(np.float32)
    batch = [cases[index] for index in np.random.default_rng(128).permutation(np.arange(count) % 3)]

    def bank(field, padding):
        return [[field(record) for record in case.evaluations] + [padding] * (4 - len(case.evaluations))
                for case in batch]

    indices = launch(bank(lambda rec: rec.probe.delta, -10), bank(lambda rec: rec.probe.slope, 0),
                     [len(case.evaluations) for case in batch], level, folder / 'index')
    args = (indices, bank(lambda rec: rec.probe.alpha, 91), bank(lambda rec: rec.cost, -90),
            bank(lambda rec: rec.efc_force.item(), 89))
    result = run(trace.build(model, (count + 127) // 128), args, level, folder / 'record')
    return model, batch, result


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('solver,count', [('Newton', 1), ('CG', 7), ('Newton', 129), ('CG', 129)])
def test_budget_commit(solver, count, level, tmp_path):
    from neuron_sim.solver.cg import cg_commit_force as _cg_commit_force
    from neuron_sim.solver.linesearch import accepted_trace_record as trace
    from tests.support import kernel_contract_checks as _testing

    model, batch, result = replay(count, level, tmp_path)
    alpha, force, delta = (result[name] for name in trace.BINDING.writes)
    segment = f'solve_{solver.lower()}@training'
    expected_step = np.array([[case.accepted.probe.alpha] for case in batch], np.float32)
    np.testing.assert_array_equal(alpha, expected_step, strict=True)
    expected = dict(efc_force=np.stack([case.accepted.efc_force for case in batch]).astype(np.float32),
                    solver_cost=np.array([[case.delta_cost] for case in batch], np.float32))
    _testing.assert_kernel_fields(segment, '*', dict(efc_force=force, solver_cost=delta), expected)
    rounded_delta = np.array([[np.float32(case.accepted.cost) - np.float32(case.start.cost)] for case in batch])
    np.testing.assert_array_equal(delta, rounded_delta, strict=True, err_msg='delta_cost is relative to record zero')
    midpoint = next(case for case in batch if len(case.evaluations) == 4)
    assert 0 < midpoint.accepted.probe.alpha != midpoint.last_trial.probe.alpha
    assert midpoint.accepted.efc_force.item() < 0 < midpoint.last_trial.efc_force.item()
    assert midpoint.delta_cost < 0 < midpoint.accepted.cost

    data = loader.put_data(midpoint.mjm, [case.source for case in batch], model, np.float32)
    search = np.stack([case.search for case in batch]).astype(np.float32)
    if solver == 'Newton':
        committed = newton_commit_point(model, data, data.qacc_smooth, search, alpha[:, 0])
        _testing.assert_kernel_fields(segment, '*', dict(efc_force=force), dict(efc_force=committed.efc_force))
        actual = dict(qacc=committed.qacc, efc_force=force)
    else:
        start_force = np.stack([case.start.efc_force for case in batch])
        args = (data.qacc_smooth, search, alpha, start_force, force, data.efc_active, data.efc_J)
        actual = run(_cg_commit_force.build(model, (count + 127) // 128), args, level, tmp_path / 'cg')
    solved = {}
    for case in batch:
        budget = len(case.evaluations)
        if budget not in solved:
            if solver == 'CG':
                case.mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG
            solved[budget], = testing.staged(case.mjm, [case.source], 'mj_fwdConstraint')
    reference = [solved[len(case.evaluations)] for case in batch]
    expected = {name: np.stack([getattr(state, name) for state in reference]) for name in actual}
    expected['solver_cost'] = np.array([[-state.solver[0].improvement if state.solver_niter[0] else 0.]
                                        for state in reference])
    testing.assert_fields(dict(**actual, solver_cost=delta), expected, segment, dtype=np.float32)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_independent_rows(level, tmp_path):
    from neuron_sim.solver.linesearch import accepted_trace_record as trace

    model = loader.put_model(testing.model('arm'))
    kernel = trace.build(model)
    count = 7
    capacity = kernel.shapes[1][2]
    rows = kernel.shapes[3][2] // capacity
    assert rows > 1
    rng = np.random.default_rng(198)
    indices = np.arange(count) % capacity
    steps, costs = rng.normal(size=(2, count, capacity)).astype(np.float32)
    forces = rng.normal(size=(count, capacity, rows)).astype(np.float32)
    result = run(kernel, (indices, steps, costs, forces), level, tmp_path)
    at = (np.arange(count), indices)
    selected = steps[at][:, None], forces[at], (costs[at] - costs[:, 0])[:, None]
    for name, expected in zip(trace.BINDING.writes, selected, strict=True):
        np.testing.assert_array_equal(result[name], expected, strict=True)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_no_constraint_rows(level, tmp_path):
    from neuron_sim.solver.linesearch import accepted_trace_record as trace
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco><option ls_iterations="2"/></mujoco>'))
    kernel = trace.build(model)
    args = tuple(np.broadcast_to(np.array(value, dtype).reshape(1, 1, -1, 1), shape).copy()
                 for value, shape, dtype in zip(([1], [0, .25], [4, 3]), kernel.shapes, kernel.dtypes, strict=True))
    assert kernel.output_names == ('alpha', 'delta_cost')
    if level == 'nki':
        with _testing.simulator_only():
            result = kernel.simulate_batch(*args)
    else:
        result, _, _ = compile_program(kernel, args, tmp_path)
    for field, value in zip(result, (.25, -1), strict=True):
        np.testing.assert_array_equal(field, np.full((128, 1, 1, 1), value, np.float32), strict=True)
