"""Trainium: two-material restitution mixing for every rule, bitwise against the NumPy reference as in the
simulator test (rebinding, broadcast and mask, invalid lanes)."""

import pytest

from tests.contact.material import test_restitution_mix as simulated
from tests.contact.material.test_restitution_mix import RULES

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('nenv', (1, 7, 129))
@pytest.mark.parametrize('rule, exact', [
    ('min', [0.25, 0.25, 0.5, 0, 0.75]),
    ('max', [0.75, 0.75, 0.5, 1, 1]),
    ('mean', [0.5, 0.5, 0.5, 0.5, 0.875]),
    ('product', [0.1875, 0.1875, 0.25, 0, 0.75]),
])
def test_rule_swap_and_rebind_on_trainium(monkeypatch, nenv, rule, exact):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_rule_swap_and_rebind(nenv, rule, exact)


@pytest.mark.parametrize('nenv', (1, 7, 129))
@pytest.mark.parametrize('rule', RULES)
def test_broadcast_and_mask_on_trainium(monkeypatch, rule, nenv):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_broadcast_and_mask(rule, nenv)


@pytest.mark.parametrize('rule', RULES)
def test_invalid_and_empty_on_trainium(monkeypatch, rule):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_invalid_and_empty(rule)
