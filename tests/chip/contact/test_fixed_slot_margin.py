"""Trainium: contact margins read from fixed slots, against the slot references as in the simulator test."""

import numpy as np
import pytest

from tests.contact.slots import test_fixed_slot_margin as simulated
from tests.contact.slots.test_fixed_slot_margin import batch  # noqa: F401

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('batch', [np.float32], indirect=True)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_fixed_slot_reads_on_trainium(monkeypatch, batch, nenv, tmp_path):  # noqa: F811
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_fixed_slot_reads(batch, nenv, False, tmp_path)


@pytest.mark.parametrize('batch', [np.float32], indirect=True)
def test_middle_hole_after_preceding_group_on_trainium(monkeypatch, batch, tmp_path):  # noqa: F811
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_middle_hole_after_preceding_group(batch, False, tmp_path)
