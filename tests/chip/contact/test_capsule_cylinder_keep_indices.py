"""Trainium: the capsule-cylinder contact indices kept after deduplication, checked as in the simulator test."""

import pytest

from tests.contact.narrowphase import test_capsule_cylinder_keep_indices as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize(('count', 'case'), [(1, 'duplicate_main'), (7, 'all_distinct'), (129, 'invalid_then_new')])
def test_selection_on_trainium(monkeypatch, count, case, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_selection(count, case, 'nki', tmp_path)
