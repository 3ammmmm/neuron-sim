"""Sequential upper-length projection for batched cables."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_tension_limit",
    summary="Ordered unilateral cable projections with resident node and multiplier state.",
    reference=("CableTensionLimit", "run"),
    kernel=("build", "CableTensionLimit", "BINDING", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
