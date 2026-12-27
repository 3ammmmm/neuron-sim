"""Trainium: contact solimp read from fixed slots, against MuJoCo C as in the simulator test."""

import numpy as np
import pytest

from tests.contact.slots import test_fixed_slot_solimp as simulated
from tests.contact.slots.test_fixed_slot_solimp import scenes, witness  # noqa: F401

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('witness', [np.float32], indirect=True)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_given_slots_on_trainium(monkeypatch, scenes, nenv, tmp_path):  # noqa: F811
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_given_slots(scenes, nenv, False, tmp_path)
