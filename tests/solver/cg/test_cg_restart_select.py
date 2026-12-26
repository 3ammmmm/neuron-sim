import numpy as np
import pytest

from neuron_sim.solver.cg.cg_restart_select import cg_restart_select
from neuron_sim.solver.cg.cg_search_direction import cg_search_direction
from tests.support.cases.cg_direction_cases import direction_cases, reference_direction


def _ordinary(inputs):
    return cg_search_direction(inputs.grad, inputs.gradold, inputs.Mgrad, inputs.Mgradold, inputs.search)[1]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('name', ['restart', 'ordinary'])
def test_single_branch(name, dtype):
    inputs = direction_cases([name], dtype)
    ordinary = _ordinary(direction_cases(['ordinary'], dtype))
    actual = cg_restart_select(np.array([name == 'restart']), inputs.Mgrad, ordinary)
    np.testing.assert_array_equal(actual, reference_direction(inputs)[2], strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('names', [('restart', 'ordinary'), ('ordinary', 'restart')])
def test_mixed_old_search(names, dtype):
    inputs = direction_cases(names, dtype)
    restart = np.array([name == 'restart' for name in names])
    candidates = direction_cases(['bound' if flag else 'ordinary' for flag in restart], dtype)
    baseline = cg_restart_select(restart, inputs.Mgrad, _ordinary(candidates))
    np.testing.assert_array_equal(baseline, reference_direction(inputs)[2], strict=True)

    inputs.search[:] = candidates.search[:] = (3, -1)
    changed = cg_restart_select(restart, inputs.Mgrad, _ordinary(candidates))
    np.testing.assert_array_equal(changed, reference_direction(inputs)[2], strict=True)
    np.testing.assert_array_equal(changed[restart], baseline[restart], strict=True)
    assert np.any(changed[~restart] != baseline[~restart])
