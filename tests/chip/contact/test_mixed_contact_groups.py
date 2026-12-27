"""Trainium: capped and fixed contact groups imported into their slots over frame sequences, bitwise against the
reference slots and within the contact_assemble kernel bounds, as in the simulator test."""

import pytest

from tests.contact.slots import test_mixed_groups as simulated

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('fixed_dim,nenv,frames', [
    (3, 7, (simulated.FIRST, simulated.SWAP)), (1, 129, (simulated.FIRST, simulated.SWAP)),
    (1, 1, (simulated.TIE,)), (3, 1, (simulated.FIRST, simulated.EMPTY, simulated.SWAP)),
], ids=['capped-first', 'fixed-first-tail', 'cutoff-tie', 'retire-refill'])
def test_mixed_groups_on_trainium(monkeypatch, tmp_path, fixed_dim, nenv, frames):
    from tests.support import kernel_contract_checks as _testing

    _testing.on_trainium(monkeypatch)
    simulated.test_mixed_groups(fixed_dim, nenv, frames, False, monkeypatch, tmp_path)
