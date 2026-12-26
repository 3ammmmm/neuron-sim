"""Moving point constraints, with a resident mass-weighted orthogonal solve."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maxcoord_moving_loop",
    summary="Simultaneous mass-weighted recovery of point loops with prescribed supports.",
    reference=("LoopResult", "run"),
    kernel=("build", "emit"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
