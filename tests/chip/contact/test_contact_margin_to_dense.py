"""Trainium: contact margins of fixed slots written as dense C-order rows, as in the simulator test."""

import numpy as np
import pytest

from tests.contact.slots import test_contact_margin_to_dense as simulated
from tests.contact.slots.test_contact_margin_to_dense import scene  # noqa: F401

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('scene', [np.float32], indirect=True, ids=['f32'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_current_frame_on_trainium(monkeypatch, tmp_path, scene, nenv):  # noqa: F811
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_current_frame(scene, False, nenv, tmp_path, monkeypatch)
