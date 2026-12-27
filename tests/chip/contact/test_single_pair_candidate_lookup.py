"""Trainium: candidate slots looked up for single-pair records, checked as in the simulator test."""

import numpy as np
import pytest

from tests.contact.slots import test_single_pair_candidate_lookup as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('nenv', [1, 129])
def test_c_active_rows_on_trainium(monkeypatch, nenv, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_c_active_rows(False, nenv, np.float32, tmp_path)


@pytest.mark.parametrize('cap', [None, 2])
def test_unsupported_ranges_on_trainium(monkeypatch, cap, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_unsupported_ranges(False, cap, tmp_path)
