"""Unilateral cable spring and guided endpoint with inelastic travel stops."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_end_buffer",
    summary="Unilateral cable spring and guided endpoint with inelastic travel stops.",
    reference=("CableEndBuffer", "run"),
    kernel=("build", "CableEndBuffer", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
