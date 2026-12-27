"""Trainium: RK4 stage activation rates, checked as in the simulator test."""

import pytest

from tests.rigid.integrators import test_rk4_stage_actdot as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('name,nenv', [('filter', 1), ('filter', 7), ('actuator/general_dyntype.xml', 129),
                                       ('actuator/arm21.xml', 7)])
def test_stage_rates_on_trainium(monkeypatch, name, nenv, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_stage_rates(name, nenv, False, tmp_path)
