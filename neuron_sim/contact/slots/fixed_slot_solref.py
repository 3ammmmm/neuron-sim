"""Read a complete solref by fixed contact slot in the caller's Context."""

import numpy as np

from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.contact.slots.contact_sensor_gather import execute_ops as execute_ops
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fixed_slot_solref",
    summary="Read two-component contact solref values by fixed contact slot from the static parameters.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, layout, params, slot, valid):
    """Borrow [Q,1] slot IDs and 0/1 flags; return an owned [Q,2] float32 tile.

    Valid IDs must address layout.contact_dim. Masked queries and slots in
    capped groups (no static owner) return zeros. Lower with execute_ops.
    """
    table = cx.temp(layout.ncon_max, 2)
    for dim in np.unique(layout.contact_dim):
        slots = np.flatnonzero(layout.contact_dim == dim)
        candidates = np.flatnonzero(params.dim == dim)
        if len(slots) != len(candidates):
            group = table.rows(int(slots[0]), len(slots))
            cx.issue('fill', group, group, 0)
            continue
        for row, candidate in zip(slots, candidates, strict=True):
            record = table.rows(int(row), 1)
            for component, value in enumerate(params.solref[candidate]):
                field = record.cols(component)
                cx.issue('fill', field, field, float(value))
    result, = gather.emit(cx, valid, slot, table)
    cx.release(table)
    return result
