"""Two-axis impulse response at a TGS contact."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_tangent_response",
    summary="Two-axis impulse response at a TGS contact.",
    reference=("tgs_tangent_response",),
    kernel=("build", "BINDING", "emit", "tgs_tangent_response"),
    static=(),
    host=(),
    device_entry="tgs_tangent_response",
    status="chip",
    internal=False,
)
