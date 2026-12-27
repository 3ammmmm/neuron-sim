"""Trainium: contact friction read from fixed slots, checked as in the simulator test."""

import pytest

from tests.contact.slots import test_fixed_slot_friction as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('nenv,tied', [(1, False), (7, True), (129, False)])
def test_given_slots_on_trainium(monkeypatch, nenv, tied, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_given_slots(nenv, tied, False, tmp_path)
