"""Device-side blocker search and variable-footprint shadow filtering."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="soft_shadow",
    summary="Batched blocker search and variable-width percentage-closer shadow filtering.",
    reference=("SoftShadow", "soft_shadow"),
    kernel=("build", "BINDING", "SoftShadow", "bind", "emit", "soft_shadow"),
    static=(),
    host=(),
    device_entry="soft_shadow",
    status="simulator",
    internal=False,
)
