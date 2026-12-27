"""Trainium: support points of a separated convex pair, checked as in the simulator test."""

import pytest

from tests.contact.convex_ccd import test_separated_support_pair as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize(('count', 'singleton'), [(1, None), (7, None), (129, None), (7, 'a'), (7, 'b')])
def test_support_pair_on_trainium(monkeypatch, count, singleton, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_support_pair(count, singleton, False, tmp_path)
