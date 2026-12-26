"""Transfer accumulated PGS contact impulses between consecutive frames."""

import numpy as np

from neuron_sim.solver.tgs.friction_disk_projection.reference import friction_disk_projection


def pgs_warmstart(old_id, old_valid, old_frame, old_impulse, new_id, new_valid, new_frame, friction):
    """Return old slot indices (-1 if unmatched) and impulses in new slot order.

    Integer IDs and boolean masks are (nenv, nslot); slot counts may differ.
    Only the first valid occurrence of each ID in each frame participates.
    Frames append (3, 3) orthonormal rows (normal, tangent1, tangent2),
    local impulses append (3,), and nonnegative friction is per new slot.
    Floating inputs share float32 or float64 precision. Replace the previous
    cache with the new IDs, mask, frame and updated impulses after solving.
    """
    source = np.full(new_id.shape, -1, dtype=np.intp)
    if not old_id.shape[1]:
        return source, np.zeros((*new_id.shape, 3), dtype=old_impulse.dtype)

    available = old_valid.copy()
    for slot in range(new_id.shape[1]):
        matches = available & new_valid[:, slot, None] & (old_id == new_id[:, slot, None])
        source[:, slot] = np.where(matches.any(axis=1), matches.argmax(axis=1), -1)
        available &= ~matches

    matched = source >= 0
    indices = (np.arange(len(source))[:, None], np.maximum(source, 0))
    previous = np.where(matched[..., None], old_impulse[indices], 0)
    basis = np.where(matched[..., None, None], old_frame[indices], 0)
    world = np.einsum('esi,esij->esj', previous, basis)
    current = np.where(matched[..., None, None], new_frame, 0)
    impulse = np.einsum('esij,esj->esi', current, world)
    normal = np.maximum(impulse[..., 0], 0)
    impulse[..., 0] = normal
    impulse[..., 1:] = friction_disk_projection(
        normal, np.where(matched, friction, 0), impulse[..., 1:], matched,
    )
    return source, impulse
