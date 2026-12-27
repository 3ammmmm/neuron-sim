"""Trainium: C-order contact records placed in their pair slots, checked as in the simulator test."""

import numpy as np
import pytest

from tests.contact.slots import test_contact_pair_record_slots as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('dtype,tied,nenv', [(np.float32, False, 129), (np.float32, True, 2)])
def test_c_records_on_trainium(monkeypatch, dtype, tied, nenv, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_c_records(monkeypatch, tmp_path, False, dtype, tied, nenv)


def test_single_pair_in_middle_slot_on_trainium(monkeypatch, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_single_pair_in_middle_slot(tmp_path, False)


@pytest.mark.parametrize('rows', [1, 2])
def test_middle_hole_and_global_distance_on_trainium(monkeypatch, rows, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_middle_hole_and_global_distance(tmp_path, False, rows)


def test_two_records_one_candidate_on_trainium(monkeypatch, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_two_records_one_candidate(tmp_path, False)
