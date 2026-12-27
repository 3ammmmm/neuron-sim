"""Trainium: the shallow capsule-ellipsoid query, against MuJoCo C and the NumPy reference as in the simulator test."""

import pytest

from tests.contact.narrowphase import test_capsule_ellipsoid_shallow as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('count', [1, 7, 129])
def test_pair_on_trainium(monkeypatch, tmp_path, count):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_pair(count, 'nki', tmp_path)
