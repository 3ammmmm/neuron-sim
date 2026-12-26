"""Projection of merged world impulses on rigid bodies onto the generalized motion axes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="coupling_generalized_load",
    summary="Projection of merged world impulses on rigid bodies onto the generalized motion axes.",
    reference=("run",),
    kernel=("build", "emit", "pack", "unpack", "run"),
    static=("STAGES", "BINDING", "Projection"),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
