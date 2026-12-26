"""Slot-parallel material selection and normal restitution for assembled contacts."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_material_step",
    summary="Slot-parallel material selection and normal restitution for assembled contacts.",
    reference=("run",),
    kernel=("build", "bind", "emit", "run"),
    static=("STAGES", "PARAMS", "BINDING", "candidate_pairs"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
