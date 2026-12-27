"""Trainium: fixed contact slots refreshed over two frames, checked as in the simulator test."""

import numpy as np
import pytest

from tests.contact.slots import test_refresh_fixed_slots_kernel as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_two_frames_on_trainium(monkeypatch, tmp_path, nenv, dtype):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_two_frames(nenv, False, dtype, tmp_path, monkeypatch)


def test_offset_group_full_to_empty_on_trainium(monkeypatch, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_offset_group_full_to_empty(False, tmp_path)
