"""Single-pair candidate write from narrowphase_ellipsoid_ellipsoid.candidates."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, Family

OPERATOR = Operator(
    name="ellipsoid_ellipsoid_slot_write",
    summary="Write one batched ellipsoid-ellipsoid pair record in place into its candidate slot.",
    reference=("write_slot",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def write_slot(family: Family, offset: int, pair_hit, cand_dist, cand_pos, cand_frame, valid, dist, pos, frame):
    """Write one batched record in place; offset is relative to the width-one family."""
    if not 0 <= offset < family.pairs.stop - family.pairs.start:
        raise IndexError('pair offset outside family')
    slot = family.slots.start + offset
    pair_hit[:, family.pairs.start + offset] = valid
    cand_dist[:, slot] = np.where(valid, dist, CONTACT_INACTIVE_DIST)
    cand_pos[:, slot] = np.where(valid[:, None], pos, 0)
    cand_frame[:, slot] = np.where(valid[:, None, None], frame, 0)
