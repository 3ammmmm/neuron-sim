"""Trainium: the group map of mixed-width contact slots, as in the simulator test."""

import numpy as np
import pytest

from tests.contact.slots import test_mixed_width_group_map as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('single,nenv', [(0, 7), (1, 129), (2, 129)], ids=['zero', 'two', 'one'])
def test_mixed_width_on_trainium(monkeypatch, tmp_path, single, nenv, dtype):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_mixed_width(single, nenv, dtype, False, monkeypatch, tmp_path)
