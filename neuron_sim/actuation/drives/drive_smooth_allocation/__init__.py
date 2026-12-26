"""Rate-limited drive force allocation with a quadratic cost on force changes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_smooth_allocation",
    summary="Rate-limited active-set allocation of drive forces to a generalized force target.",
    reference=("SmoothAllocationResult", "run"),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
