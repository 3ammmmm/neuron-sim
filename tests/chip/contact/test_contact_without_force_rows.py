"""Trainium: contact-local forces recovered from same-frame constraint rows, checked as in the simulator test."""

import pytest

from tests.contact.core import test_contact_without_force_rows as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
@pytest.mark.parametrize('nenv,dim', [(1, 3), (7, 1), (7, 4), (129, 6)])
def test_same_frame_on_trainium(monkeypatch, tmp_path, cone, nenv, dim):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_same_frame(monkeypatch, tmp_path, cone, nenv, dim, False)
