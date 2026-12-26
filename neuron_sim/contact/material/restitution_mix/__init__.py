"""Two-material restitution mixing by min, max, mean or product."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="restitution_mix",
    summary="Mix two materials' restitution coefficients by min, max, mean or product.",
    reference=("restitution_mix",),
    kernel=("build", "BINDING", "MixSpec", "bind", "emit", "restitution_mix"),
    static=(),
    host=(),
    device_entry="restitution_mix",
    status="simulator",
    internal=False,
)
