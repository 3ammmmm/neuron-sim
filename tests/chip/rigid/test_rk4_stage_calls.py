"""Trainium: the RK4 stage reads and increments of one stage call, against MuJoCo C as in the simulator test."""

import pytest

from tests.rigid.integrators import test_rk4_stage_calls as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('nenv,qpos,qvel', [(1, 0.4, 0.), (7, 0., 1.), (129, 0.4, 1.)],
                         ids=['displaced', 'moving', 'mixed'])
def test_stage_reads_and_increment_on_trainium(monkeypatch, tmp_path, nenv, qpos, qvel):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_stage_reads_and_increment(nenv, qpos, qvel, 'nki', tmp_path)
