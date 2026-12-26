"""Read fixed-slot inclusion margins in this frame's C contact order."""


def contact_margin_to_dense(contact_includemargin, record_to_slot):
    """Return one margin vector per environment, omitting dropped and padded rows."""
    return tuple(margins[slots[slots >= 0]]
                 for margins, slots in zip(contact_includemargin, record_to_slot, strict=True))
