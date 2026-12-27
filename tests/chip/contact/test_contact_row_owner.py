"""Trainium: the contact that owns each constraint row, checked as in the simulator test."""

import numpy as np
import pytest

from tests.contact.slots import test_contact_row_owner as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('reserved,nenv', [(False, 7), (True, 129)], ids=['c_rows', 'reserved_rows'])
def test_witness_rows_on_trainium(monkeypatch, reserved, nenv, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_witness_rows(False, np.float32, reserved, nenv, tmp_path)


def test_given_intervals_on_trainium(monkeypatch, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_given_intervals(False, tmp_path)
