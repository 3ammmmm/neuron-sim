"""Read retained fixed-slot dimensions in this frame's C contact order."""


def contact_dim_to_dense(contact_dim, record_to_slot):
    """Return one dimension vector per environment, omitting dropped records and padding."""
    return tuple(dims[slots[slots >= 0]] for dims, slots in zip(contact_dim, record_to_slot, strict=True))
