"""Trainium: the external witness point of an ellipsoid, checked as in the simulator test."""

import pytest

from tests.contact.narrowphase import test_ellipsoid_external_witness as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('count', [1, 7, 129])
def test_external_witness_on_trainium(monkeypatch, tmp_path, count):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch, returns_tuple=True)
    simulated.test_external_witness(count, 1, tmp_path)
