import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton.newton_next_row_residual.reference import newton_next_row_residual
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.support.cases.accepted_budget_witness import accepted_budget_witness
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_ls_budget_exit_index import launch


def evaluate(kernel, fields, level, folder):
    from tests.support import kernel_contract_checks as _testing

    count = len(fields[0])
    lanes = np.arange(128 * kernel.G) % count
    args = tuple(np.asarray(field, dtype)[lanes].reshape(shape)
                 for field, dtype, shape in zip(fields, kernel.dtypes, kernel.shapes, strict=True))
    if level == 'nki':
        with _testing.simulator_only():
            actual = kernel.simulate_batch(*args)
    else:
        actual, _, _ = compile_program(kernel, args, folder)
    return actual.reshape(len(lanes), -1)[:count]


def check(actual, expected):
    from tests.support import kernel_contract_checks as _testing

    _testing.assert_kernel_fields('solve_newton@training', '*', {'Jaref': actual}, {'Jaref': expected})


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('budgets,count', [((4,), 1), ((2,), 7), ((2, 4), 129)])
def test_friction_budget(budgets, count, level, tmp_path):
    from neuron_sim.solver.newton.newton_next_row_residual import kernel as residual

    cases = [accepted_budget_witness(budget) for budget in budgets]
    model = loader.put_model(cases[-1].mjm).cast(np.float32)
    capacity = model.opt.ls_iterations
    order = np.random.default_rng(134).permutation(np.arange(count) % len(cases))
    batch = [cases[index] for index in order]

    def history(field, pad):
        return np.array([[field(entry) for entry in case.evaluations] + [pad] * (capacity - len(case.evaluations))
                         for case in batch], np.float32)

    lengths = np.array([len(case.evaluations) for case in batch])
    index = launch(history(lambda rec: rec.probe.delta, -1), history(lambda rec: rec.probe.slope, 0),
                   lengths, level, tmp_path / 'index')
    np.testing.assert_array_equal(index, np.where(lengths == 4, 2, 0))
    alpha = history(lambda rec: rec.probe.alpha, 17)
    np.testing.assert_array_equal(alpha[np.arange(count), index], np.where(lengths == 4, 1 / 3, 0).astype(np.float32))
    data = loader.put_data(cases[-1].mjm, [case.source for case in batch], model, np.float32)
    active = data.efc_active
    start = init_context(model, data, data.qacc_smooth).Jaref
    rate = search_row_slope(data.efc_J, active, np.stack([case.search for case in batch]).astype(np.float32))
    expected = newton_next_row_residual(start, rate, alpha, index, active)
    fields = index, history(lambda rec: rec.qacc.item(), 19), data.efc_J, data.efc_aref, active
    actual = evaluate(residual.build(model, (count + 127) // 128), fields, level, tmp_path / 'rows')
    assert np.all(active.sum(axis=1) == 1)
    check(actual[active], expected[active])
    np.testing.assert_array_equal(actual[lengths == 2], start[lengths == 2], strict=True)
    solved_rows = []
    for case in cases:
        solved, = testing.staged(case.mjm, [case.source], 'mj_fwdConstraint')
        solved_rows.append(case.source.efc_J.reshape(1, -1) @ solved.qacc - case.source.efc_aref)
    testing.assert_fields({'Jaref': actual[active]}, {'Jaref': np.stack(solved_rows)[order].ravel()},
                          'solve_newton@training', dtype=np.float32)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_independent_records_and_rows(level, tmp_path):
    from neuron_sim.solver.newton.newton_next_row_residual import kernel as residual

    model = loader.put_model(testing.model('arm'))
    kernel = residual.build(model)
    count, capacity = 7, model.opt.ls_iterations
    rows, dofs = kernel.shapes[2][2:]
    assert rows > 1 and dofs > 1
    rng = np.random.default_rng(341)

    def values(shape):
        return rng.integers(-16, 17, shape).astype(np.float32) / 8

    bank = values((count, capacity, dofs))
    jac, aref = values((count, rows, dofs)), values((count, rows))
    active = rng.random((count, rows)) > .5
    jac[~active] = np.nan
    index = np.arange(count) % capacity
    expected = np.einsum('erv,ev->er', jac, bank[np.arange(count), index]) - aref
    actual = evaluate(kernel, (index, bank, jac, aref, active), level, tmp_path)
    check(actual[active], expected[active])
    np.testing.assert_array_equal(actual[~active], np.zeros_like(expected[~active]), strict=True)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_no_rows(level, tmp_path):
    from neuron_sim.solver.newton.newton_next_row_residual import kernel as residual

    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    kernel = residual.build(model)
    assert kernel.input_names == ('source_index',) and kernel.output_names == ('_empty',)
    index = np.zeros((1, 1), np.int32)
    np.testing.assert_array_equal(evaluate(kernel, (index,), level, tmp_path), index, strict=True)
