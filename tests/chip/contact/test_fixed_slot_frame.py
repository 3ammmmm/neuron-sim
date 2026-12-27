"""Trainium: contact frames read from fixed slots, checked as in the simulator test."""

import pytest

from tests.contact.slots import test_fixed_slot_frame as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_fixed_slot_frame_on_trainium(monkeypatch, tmp_path, nenv):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_fixed_slot_frame(nenv, False, tmp_path)
