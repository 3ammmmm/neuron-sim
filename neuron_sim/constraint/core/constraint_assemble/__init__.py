"""Assemble all constraint families into rows with weights and reference accelerations."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="constraint_assemble",
    summary="Assemble all constraint families into rows with weights and reference accelerations.",
    reference=("kbi", "finish", "run"),
    kernel=("build", "constants", "emit", "execute_ops", "sbuf_bytes"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
