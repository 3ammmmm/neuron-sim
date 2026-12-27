"""Trainium: RK4 midpoint positions of the third stage, against MuJoCo C as in the simulator test."""

import pytest

from tests.rigid.integrators import test_rk4_stage3_position as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('motion,nenv,group', [('translation', 1, 1), ('rotation', 7, 1), ('translation', 129, 2)])
def test_midpoint_positions_on_trainium(monkeypatch, tmp_path, record_property, motion, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_midpoint_positions(motion, nenv, group, False, tmp_path, record_property)
