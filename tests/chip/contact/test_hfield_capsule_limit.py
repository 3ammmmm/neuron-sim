"""Trainium: the 50-contact limit of height-field capsule pairs, checked as in the simulator test."""

import pytest

from tests.contact.hfield import test_hfield_capsule_limit as simulated

pytestmark = pytest.mark.chip


def test_counts_on_trainium(monkeypatch, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_counts('sim', tmp_path)


@pytest.mark.parametrize('filtered', [False, True])
def test_origins_on_trainium(monkeypatch, tmp_path, filtered):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_origins(filtered, 'sim', tmp_path, monkeypatch)


def test_coincident_prisms_on_trainium(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_coincident_prisms()


@pytest.mark.parametrize('count', [9, 63])
def test_empty_and_sparse_on_trainium(monkeypatch, count):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_empty_and_sparse(count)
