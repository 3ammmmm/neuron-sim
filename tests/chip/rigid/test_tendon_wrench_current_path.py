"""Trainium: tendon body wrenches along the current path, forward and reverse, checked as in the simulator test."""

import pytest

from tests.rigid.tendons import test_current_path as simulated
from tests.rigid.tendons.test_current_path import model  # noqa: F401

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('initial', [0, 1], ids=['forward', 'reverse'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_current_path_on_trainium(monkeypatch, tmp_path, model, nenv, initial):  # noqa: F811
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_current_path(model, nenv, initial, False, tmp_path)
