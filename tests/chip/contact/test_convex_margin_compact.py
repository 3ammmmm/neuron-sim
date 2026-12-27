"""Trainium: compaction of convex margin candidates, checked as in the simulator test."""

import pytest

from tests.contact.convex_ccd import test_convex_margin_compact as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('size,reverse,tied,mask', [(1, False, False, False), (2, True, False, False),
                                                    (129, False, False, False), (129, True, False, False),
                                                    (2, False, True, False), (2, False, False, True)])
def test_compact_on_trainium(monkeypatch, size, reverse, tied, mask, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_compact(size, reverse, tied, mask, False, tmp_path)
