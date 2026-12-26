"""Read all CONTACT stages together from assembled contact and solver slots."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_contact",
    summary="Read every CONTACT sensor from the assembled contact slots and the solved constraint rows.",
    reference=("run",),
    kernel=("build", "execute_ops", "emit", "candidate_table", "sbuf_bytes"),
    static=("STAGES", "BINDING", "FIELD_WIDTHS", "RECORD_SIZE", "Group", "groups", "mesh_planes"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
