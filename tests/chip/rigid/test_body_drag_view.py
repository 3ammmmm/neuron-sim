"""Trainium: per-body drag, torque and power from body-fixed flow points, checked as in the simulator test."""

import pytest

from tests.rigid.loads import test_body_drag_view as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('ids', simulated.OWNERS)
@pytest.mark.parametrize('case,nenv', [*simulated.CASES, ('affine', 2048)])
def test_nki_on_trainium(monkeypatch, case, nenv, ids):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_nki(case, nenv, ids)
