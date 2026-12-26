"""Commit one frame of contact counts and the sticky overflow diagnostics."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="resident_contact_overflow",
    summary="Commit one frame of contact counts, without reading or moving contact records.",
    reference=(),
    kernel=("build", "BINDING", "emit_block", "emit_group", "emit", "sbuf_bytes"),
    static=(),
    host=("ContactOverflow", "build"),
    device_entry=None,
    status="simulator",
    internal=False,
)
