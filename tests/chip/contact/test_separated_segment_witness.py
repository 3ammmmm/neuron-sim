"""Trainium: witness points of separated segments, checked as in the simulator test."""

import pytest

from tests.contact.convex_ccd import test_separated_segment_witness as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('count', [1, 7, 129])
def test_segment_witness_on_trainium(monkeypatch, count, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_segment_witness(count, 1, tmp_path)
