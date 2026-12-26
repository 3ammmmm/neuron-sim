import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton.newton_next_row_residual.reference import newton_next_row_residual
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.support.cases.accepted_budget_witness import accepted_budget_witness


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('budget, expected_index', [(4, 2), (2, 0)])
def test_next_row_residual(budget, expected_index, dtype):
    witness = accepted_budget_witness(budget)
    mjm, source = witness.mjm, witness.source
    records = witness.evaluations
    source_index, = [index for index, entry in enumerate(records) if entry is witness.accepted]
    last_index = len(records) - 1
    assert (source_index, last_index) == (expected_index, budget - 1)
    trial_alpha = np.array([[entry.probe.alpha for entry in records]], dtype=dtype)
    assert trial_alpha[0, source_index] == dtype(1 / 3 if budget == 4 else 0)

    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    start = init_context(model, data, data.qacc_smooth).Jaref
    rate = search_row_slope(data.efc_J, data.efc_active, witness.search[None].astype(dtype))
    solved, = testing.staged(mjm, [source], 'mj_fwdConstraint')
    expected = source.efc_J.reshape(source.nefc, mjm.nv) @ solved.qacc - source.efc_aref
    active = data.efc_active[0]
    assert np.count_nonzero(active) == source.nefc == 1

    def check(index):
        residual = newton_next_row_residual(start, rate, trial_alpha, np.array([index]), data.efc_active)
        testing.assert_fields({'Jaref': residual[0, active]}, {'Jaref': expected}, 'solve_newton@training', dtype=dtype)
        return residual

    actual = check(source_index)
    if budget == 2:
        np.testing.assert_array_equal(actual, start, strict=True)
    else:
        with pytest.raises(AssertionError, match='^Jaref: .* > '):
            check(last_index)


def test_each_environment_reads_its_own_record():
    start = np.array([[1., 4.], [2., 5.]])
    rate = np.array([[2., -4.], [8., 2.]])
    history = np.array([[0., 1., 0.5], [0., 0.25, 1.]])
    active = np.array([[True, False], [True, True]])
    result = newton_next_row_residual(start, rate, history, np.array([2, 1]), active)
    testing.assert_fields({'Jaref': result}, {'Jaref': [[2., 0.], [4., 5.5]]}, 'solve_newton@training')
