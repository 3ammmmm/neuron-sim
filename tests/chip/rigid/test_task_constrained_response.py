"""Trainium: free and constrained task-space response through active constraint rows, against the NumPy reference with
the simulator test's bounds."""

import pytest

from tests.rigid.loads import test_task_constrained_response as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('name', ['empty', 'inactive', 'partial', 'soft', 'locked', 'duplicate', 'scale', 'invalid',
                                  'tail'])
def test_response_on_trainium(monkeypatch, name, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_response('nki', name, tmp_path)
