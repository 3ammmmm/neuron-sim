"""Trainium: fixed contact slots unpacked into dense C-order records, bitwise against the record reference and within
the contact_assemble kernel bounds of MuJoCo C, as in the simulator test."""

import pytest

from tests.contact.slots import test_contact_record_unpack as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_current_frame_on_trainium(monkeypatch, tmp_path, nenv):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_current_frame(nenv, False, tmp_path, monkeypatch)


def test_exact_integers_on_trainium(monkeypatch, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_exact_integers(False, tmp_path)
