"""mixed_contact_dim_force as a query: the generalized force of the contact rows alone in the stepped state."""

import numpy as np
import pytest

from neuron_sim.types import ConstraintType
from tests.constraint.wiring.test_constraint_row_view import row_keys, stepped
from tests.support import fixtures as testing

FIELDS = ('contact_cand', 'efc_force', 'efc_J')
CONTACTS = (ConstraintType.CONTACT_FRICTIONLESS, ConstraintType.CONTACT_PYRAMIDAL, ConstraintType.CONTACT_ELLIPTIC)


@pytest.mark.simulator
def test_mixed_contact_dim_force_query():
    nenv = 3
    sim = stepped(nenv, 'sim')
    state = {**sim.read(*FIELDS), **row_keys(sim, nenv)}
    result = sim.query('mixed_contact_dim_force')
    contact = np.isin(state['efc_type'], CONTACTS)
    slot = np.where(contact, state['efc_id'], 0)
    live = contact & (np.take_along_axis(state['contact_cand'], slot, axis=1) >= 0)
    owners = np.where(live, state['efc_id'], -1)
    assert live.any() and (~live).any()
    np.testing.assert_array_equal(result['efc_id'], owners)
    np.testing.assert_array_equal(result['efc_active'], live)
    expected = np.einsum('erv,er->ev', state['efc_J'].astype(np.float64), np.where(live, state['efc_force'], 0))
    testing.assert_fields({'qfrc_constraint': result['qfrc_constraint']},
                          {'qfrc_constraint': expected.astype(np.float32)}, 'solve_cg@training', dtype=np.float32)


def test_mixed_contact_dim_force_needs_a_kernel_device():
    sim = stepped(1)
    with pytest.raises(NotImplementedError, match='reference'):
        sim.query('mixed_contact_dim_force')
