"""Trainium: the source geometry, slot and count of each assembled contact, bitwise against the expected origins as in
the simulator test, standalone and as a stage of a resident plan."""

import pytest

from tests.contact.core import test_resident_contact_origin as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('nenv', simulated.ENVIRONMENTS)
@pytest.mark.parametrize('capped', [False, True])
@pytest.mark.parametrize('forward', [False, True])
def test_assembly_on_trainium(monkeypatch, nenv, capped, forward):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_assembly(nenv, capped, forward)


@pytest.mark.parametrize('capped', [False, True])
def test_resident_ports_on_trainium(monkeypatch, capped):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_resident_ports(capped)


def test_geometry_order_is_not_numeric_on_trainium(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_geometry_order_is_not_numeric()
