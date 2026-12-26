"""Assemble pyramidal rows from compact friction and fixed-slot geometry."""

from neuron_sim.constraint.contact_rows.pyramid_slot_rows import pyramid_slot_rows
from neuron_sim.contact.slots.scatter_contact_friction import scatter_contact_friction


def pyramid_slot_friction(contact_dim, efc_address, axis_jac, friction, record_to_slot, contact_friction, efc_J):
    """Map this frame's compact five-vectors to slots before writing addressed row pairs."""
    slot_friction = scatter_contact_friction(friction, record_to_slot, contact_friction)
    return pyramid_slot_rows(contact_dim, efc_address, axis_jac, slot_friction, efc_J)
