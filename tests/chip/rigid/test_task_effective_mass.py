"""Trainium: task-space effective mass and generalized response from the factored mass matrix, against the NumPy
reference with the simulator test's bounds."""

import pytest

from tests.rigid.loads import test_task_effective_mass as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('case', ['coupled', 'locks', 'zero', 'dynamic', 'projection', 'scales', 'bad', 'cutoff',
                                  'tail', 'small_load', 'no_dofs', 'empty_task'])
def test_query_on_trainium(monkeypatch, case, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_query('nki', case, tmp_path)
