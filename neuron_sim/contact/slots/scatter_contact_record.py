"""Import a packed contact frame using the caller's resident slot maps."""

from neuron_sim.contact.slots import contact_scatter_efc_address as address
from neuron_sim.contact.slots import contact_scatter_friction as friction
from neuron_sim.contact.slots import contact_solver_params_scatter as solver
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.slots import scatter_contact_dim as dimension
from neuron_sim.contact.slots.scatter_contact_geometry import kernel as geometry
from neuron_sim.contact.slots import scatter_contact_margin as margin
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="scatter_contact_record",
    summary="Import a packed contact frame into fixed slots using the caller's resident slot maps.",
    reference=(),
    kernel=("execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def execute_ops(tiles, ops, lower=_conv.execute_ops):
    def lower_address(tiles, ops):
        address.execute_ops(tiles, ops, lower)

    def lower_params(tiles, ops):
        friction.execute_ops(tiles, ops, lower_address)

    geometry.execute_ops(tiles, ops, lower_params)


def emit(cx, slot_to_record, record_to_slot, target_cand, target_geom, target_friction, target_solref,
         target_solimp, geom, dist, pos, frame, packed_friction, solref, solimp, includemargin, dim,
         efc_address, layout_dim):
    """Borrow both current maps and input tiles. Return owned ncon, cand, geom, dist,
    pos, frame, friction, solref, solimp, includemargin, dim and original efc_address.

    A retained slot has a caller-supplied candidate ID; unclaimed slots and
    dropped/padded records have map entry -1. layout_dim is static per slot.
    """
    records, slots = geom.shape[0], slot_to_record.shape[1]
    if (record_to_slot.shape != (1, records) or dim.shape != (1, records) or efc_address.shape != (1, records)
            or target_friction.shape != (slots, 5) or target_solref.shape != (slots, 2)):
        raise ValueError('expected one common packed capacity and one common slot layout')
    geometry_slots = geometry.emit(cx, slot_to_record, target_cand, target_geom, geom, dist, pos, frame)
    friction_slots = friction.emit(cx, packed_friction, record_to_slot, target_friction)
    solver_slots = solver.emit(cx, solref, solimp, record_to_slot, target_solref, target_solimp)
    return (*geometry_slots, friction_slots, *solver_slots,
            margin.emit(cx, includemargin, record_to_slot, slots),
            dimension.emit(cx, dim, slot_to_record, layout_dim),
            address.emit(cx, efc_address, slot_to_record))
