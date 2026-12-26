"""Sequential fixed-normal friction correction on post-solve velocities."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="noslip_sweep",
    summary="Sequential fixed-normal friction sweeps on post-solve velocities.",
    reference=("noslip_sweep",),
    kernel=("build", "BINDING", "emit", "noslip_sweep"),
    static=(),
    host=(),
    device_entry="noslip_sweep",
    status="simulator",
    internal=False,
)
