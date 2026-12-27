"""Trainium: the second height-field sphere pair of mixed ranges, checked as in the simulator test."""

import pytest

from tests.contact.hfield import test_hfield_sphere_mixed_ranges as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('count', [1, 129])
def test_second_pair_on_trainium(monkeypatch, count, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_second_pair('nki', count, tmp_path, monkeypatch)
