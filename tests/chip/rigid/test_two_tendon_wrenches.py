"""Trainium: body wrenches of two tendons sharing a path, against MuJoCo C as in the simulator test."""

import pytest

from tests.rigid.tendons import test_two_tendon_wrenches as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize(('case', 'nenv'), [('shared', 1), ('load', 7), ('point', 129)])
def test_two_tendons_on_trainium(monkeypatch, tmp_path, case, nenv):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_two_tendons(case, nenv, False, tmp_path)
