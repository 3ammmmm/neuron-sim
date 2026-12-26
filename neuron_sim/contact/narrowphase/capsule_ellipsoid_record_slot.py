"""Single-pair candidate write following narrowphase_capsule_ellipsoid.run."""

import numpy as np

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="capsule_ellipsoid_record_slot",
    summary="Replace one capsule-ellipsoid candidate slot with a precomputed record.",
    reference=("capsule_ellipsoid_record_slot",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def capsule_ellipsoid_record_slot(model, data, geom_pair, record):
    """Return Data with one (capsule, ellipsoid) slot replaced in all environments.

    record is (valid, dist, pos, frame), batched by environment with no slot axis.
    Its frame already points from capsule to ellipsoid.
    """
    model = model.cast(data.dtype)
    layout = make_contact_layout(model)
    for family in layout.families:
        if family.name != 'capsule_ellipsoid':
            continue
        matches = np.flatnonzero(np.all(layout.pair_geom[family.pairs] == geom_pair, axis=1))
        if matches.size == 1:
            slot = family.slots.start + matches[0]
            break
    else:
        raise ValueError(f'Expected one capsule–ellipsoid slot for ordered geom pair {geom_pair}')

    valid, dist, pos, frame = record
    inactive = np.maximum(CONTACT_INACTIVE_DIST, make_contact_params(model).includemargin[slot])
    cand_dist, cand_pos, cand_frame = data.cand_dist.copy(), data.cand_pos.copy(), data.cand_frame.copy()
    cand_dist[:, slot] = np.where(valid, dist, inactive)
    cand_pos[:, slot] = np.where(valid[:, None], pos, 0)
    cand_frame[:, slot] = np.where(valid[:, None, None], frame, 0)
    return data.replace(cand_dist=cand_dist, cand_pos=cand_pos, cand_frame=cand_frame)
