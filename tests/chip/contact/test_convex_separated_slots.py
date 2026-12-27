"""Trainium: separated convex pairs written to their candidate slots, checked as in the simulator test."""

import pytest

from tests.contact.convex_ccd import test_convex_separated_slots as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('count', [1, 7, 129])
def test_separated_slots_on_trainium(monkeypatch, count, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_separated_slots(count, False, tmp_path)
