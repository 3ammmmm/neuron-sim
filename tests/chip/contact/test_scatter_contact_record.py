"""Trainium: contact records scattered into fixed slots, as in the simulator test."""

import pytest

from tests.contact.slots import test_scatter_contact_record as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize(('nenv', 'full_to_empty'), [(1, False), (7, False), (129, False), (2, True)],
                         ids=['middle-hole', 'different-maps', 'retirement', 'full-to-empty'])
def test_scatter_record_on_trainium(monkeypatch, tmp_path, nenv, full_to_empty):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_scatter_record(nenv, full_to_empty, False, tmp_path, monkeypatch)
