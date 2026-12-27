"""Trainium: masked slot writes of uncapped contacts, checked as in the simulator test."""

import pytest

from tests.contact.slots import test_uncapped_contact_slot_indices as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize(('dims', 'patterns', 'nenv'), [
    ((3, 3, 3), ((0, 1, 1),), 1),
    ((3, 3, 3), ((1, 0, 1),), 1),
    ((3, 1, 3, 3), ((0, 1, 1, 1),), 7),
    ((3, 3, 3), ((0, 1, 1), (1, 0, 1), (1, 1, 1), (0, 0, 0)), 129),
], ids=['first_empty', 'middle_empty', 'preceding_group', 'different_holes'])
def test_masked_slot_writes_on_trainium(monkeypatch, dims, patterns, nenv, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_masked_slot_writes(dims, patterns, nenv, False, tmp_path)
