"""Trainium: the constraint force rows of each contact slot, bitwise as in the simulator test."""

import pytest

from tests.contact.core import test_contact_slot_force_rows as simulated
from tests.contact.core.test_contact_slot_force_address import witness  # noqa: F401

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('reserved,nenv', [(False, 7), (True, 129)], ids=['source', 'assembled'])
def test_slot_force_address_on_trainium(monkeypatch, witness, reserved, nenv, tmp_path):  # noqa: F811
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_slot_force_address(witness, reserved, nenv, False, tmp_path)


def test_nonmonotone_partial_ranges_on_trainium(monkeypatch, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_nonmonotone_partial_ranges(False, tmp_path)


def test_boundary_on_trainium(monkeypatch, tmp_path):
    """The full boundary case; the empty one has no rows to read."""
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_boundary(2, False, tmp_path)
