"""Centre-of-mass position stage that consumes the committed randomized body parameters."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="randomize_com_entry",
    summary="Centre-of-mass positions from the current pose and the three committed randomized body parameters.",
    reference=("run",),
    kernel=("build",),
    static=("STAGES", "port", "BINDING"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
