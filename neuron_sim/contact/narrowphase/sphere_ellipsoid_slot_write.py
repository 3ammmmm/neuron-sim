"""Pair-local writeback from narrowphase_sphere_ellipsoid.run."""

import numpy as np

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, Family
from neuron_sim.types import Data
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sphere_ellipsoid_slot_write",
    summary="Write per-pair sphere-ellipsoid contact records into their candidate slots for chosen rows.",
    reference=("sphere_ellipsoid_slot_write",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def sphere_ellipsoid_slot_write(data: Data, family: Family, includemargin, records) -> Data:
    """Write (family offset, environment rows, (valid, dist, pos, frame)) batches.

    Each sphere–ellipsoid pair owns one candidate. Rows omitted for a pair
    retain their old values; a supplied invalid row clears its candidate.
    """
    hit, distance, position, frame = (getattr(data, name).copy() for name in
                                      ('pair_hit', 'cand_dist', 'cand_pos', 'cand_frame'))
    for offset, rows, (valid, dist, pos, axes) in records:
        if not 0 <= offset < family.pairs.stop - family.pairs.start:
            raise IndexError('pair offset outside family')
        slot = family.slots.start + offset
        inactive = max(CONTACT_INACTIVE_DIST, includemargin[slot])
        hit[rows, family.pairs.start + offset] = valid
        distance[rows, slot] = np.where(valid, dist, inactive)
        position[rows, slot] = np.where(valid[:, None], pos, 0)
        frame[rows, slot] = np.where(valid[:, None, None], axes, 0)
    return data.replace(pair_hit=hit, cand_dist=distance, cand_pos=position, cand_frame=frame)
