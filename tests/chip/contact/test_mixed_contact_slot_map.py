"""Trainium: the slot map of mixed contact groups, checked as in the simulator test."""

import pytest

from tests.contact.slots import test_mixed_contact_slot_map as simulated
from tests.contact.slots.test_mixed_contact_slot_map import model  # noqa: F401

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_slot_map_on_trainium(monkeypatch, model, nenv, tmp_path):  # noqa: F811
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_slot_map(model, nenv, False, tmp_path)


def test_pair_mask_and_margin_on_trainium(monkeypatch, model):  # noqa: F811
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_pair_mask_and_margin(model)
