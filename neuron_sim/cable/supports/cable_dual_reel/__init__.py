"""Two runtime reel commands sharing a material span and one ordered projection."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_dual_reel",
    summary="Two runtime reel commands sharing a material span and one ordered projection.",
    reference=("run",),
    kernel=("build", "emit", "run"),
    static=("STAGES", "State", "CableDualReel", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
