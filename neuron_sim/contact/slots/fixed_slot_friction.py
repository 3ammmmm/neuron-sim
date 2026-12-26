"""Read friction for supplied fixed contact slots in a caller-owned Context."""

import nki.language as nl
import numpy as np

from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.contact.slots.contact_sensor_gather import execute_ops as execute_ops
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fixed_slot_friction",
    summary="Read the owner candidate, validity and friction of queried fixed contact slots in the caller's context.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, layout, params, slot, valid):
    """Borrow [Q,1] slot IDs and 0/1 flags. Return candidate, valid and friction.

    Valid IDs address layout.contact_dim; a capped group has no fixed owner.
    Missing owners return (-1, 0, zeros(5)). Lower with execute_ops.
    """
    count = layout.ncon_max
    owners = cx.temp(count, 1, nl.int32)
    friction = cx.temp(count, 5)
    for dim in np.unique(layout.contact_dim):
        rows = np.flatnonzero(layout.contact_dim == dim)
        candidates = np.flatnonzero(params.dim == dim)
        if len(rows) != len(candidates):
            for table in (owners, friction):
                group = table.rows(int(rows[0]), len(rows))
                cx.issue('fill', group, group, 0)
            continue
        for row, candidate in zip(rows, candidates, strict=True):
            owner = owners.rows(int(row), 1)
            cx.issue('fill', owner, owner, int(candidate) + 1)
            record = friction.rows(int(row), 1)
            for component, value in enumerate(params.friction[candidate]):
                field = record.cols(component)
                cx.issue('fill', field, field, float(np.float32(value)))
    identity, result = gather.emit(cx, valid, slot, owners, friction)
    cx.release(friction)
    cx.release(owners)
    present = cx.temp(*identity.shape, nl.int32)
    if identity.shape[0]:
        cx.issue('ge', present, identity, 1)
        cx.issue('offset', identity, identity, -1)
    return identity, present, result
