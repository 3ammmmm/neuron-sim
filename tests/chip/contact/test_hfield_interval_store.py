"""Trainium: height-field contact intervals stored in slots, checked as in the simulator test."""

import numpy as np
import pytest

from tests.contact.hfield import test_hfield_interval_store as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('count,intervals', [(1, ((3, 3),)), (7, ((1, 2), (3, 3))), (129, ((1, 2), (3, 3)))])
def test_slots_on_trainium(monkeypatch, count, intervals, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_slots(count, intervals, False, tmp_path)


def test_c_contacts_on_trainium(monkeypatch, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_c_contacts(np.float32, False, tmp_path)
