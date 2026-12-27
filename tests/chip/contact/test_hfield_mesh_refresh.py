"""Trainium: height-field mesh prisms refreshed per step, checked as in the simulator test."""

import pytest

from tests.contact.hfield import test_mesh_refresh as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('count', [1, 7, 129])
def test_refresh_on_trainium(monkeypatch, tmp_path, count):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_refresh('nki', count, tmp_path)
