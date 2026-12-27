"""Trainium: height-field capsule contacts scattered to their source slots, checked as in the simulator test."""

import pytest

from tests.contact.hfield import test_hfield_capsule_scatter as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('nenv,patterns', [(1, ((0, 3),)), (1, ((),)), (7, ((2,), (1, 3), ())),
                                          (129, ((1, 3), (0,), (), (2,)))],
                         ids=['first-last', 'zero', 'mixed', 'two-groups'])
def test_source_slots_on_trainium(monkeypatch, nenv, patterns, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_source_slots(nenv, patterns, False, tmp_path)
