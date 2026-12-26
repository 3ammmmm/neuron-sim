"""Oriented box contact patches and supporting-edge witnesses."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_box_box",
    summary="Oriented box contact patches and supporting-edge witnesses, compacted into the contact buffer.",
    reference=("candidates", "run"),
    kernel=("build", "emit", "execute_ops", "sbuf_bytes"),
    static=("STAGES", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
