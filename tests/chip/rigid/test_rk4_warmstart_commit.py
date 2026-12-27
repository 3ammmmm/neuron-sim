"""Trainium: the RK4 step with contact commits qpos, qvel and the fourth-stage acceleration as the next warmstart,
checked against MuJoCo C and the NumPy reference with the simulator test's tolerances."""

import pytest

from tests.rigid.integrators import test_rk4_warmstart_commit as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('count,offset', [(1, 0), (1, 1), (1, 2), (1, 3), (7, 0), (129, 0)])
def test_commit_on_trainium(monkeypatch, tmp_path, count, offset):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_commit(monkeypatch, tmp_path, 'nki', count, offset)
