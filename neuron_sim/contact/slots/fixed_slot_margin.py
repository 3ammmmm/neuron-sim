"""Read an uncapped contact slot's includemargin in the caller's Context."""

import numpy as np

from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.contact.slots.contact_sensor_gather import execute_ops as execute_ops
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fixed_slot_margin",
    summary="Read the inclusion margin of queried uncapped fixed contact slots in the caller's context.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, layout, params, slot, valid):
    """Borrow [Q,1] slot IDs and query flags; return an owned float32 [Q,1].

    Enabled queries must address uncapped groups, but need not address active
    contacts. Disabled queries return zero regardless of their index.
    """
    margins = cx.temp(layout.ncon_max, 1)
    for dim in np.unique(layout.contact_dim):
        rows = np.flatnonzero(layout.contact_dim == dim)
        candidates = np.flatnonzero(params.dim == dim)
        if len(rows) != len(candidates):
            unused = margins.rows(int(rows[0]), len(rows))
            cx.issue('fill', unused, unused, 0)
            continue
        for row, candidate in zip(rows, candidates, strict=True):
            field = margins.rows(int(row), 1)
            cx.issue('fill', field, field, float(np.float32(params.includemargin[candidate])))
    result, = gather.emit(cx, valid, slot, margins)
    cx.release(margins)
    return result
