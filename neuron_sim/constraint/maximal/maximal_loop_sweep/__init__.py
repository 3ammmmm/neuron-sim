"""Static endpoint ownership and sequential maximal-coordinate equality sweeps."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_loop_sweep",
    summary="Static endpoint ownership and sequential maximal-coordinate equality sweeps.",
    reference=("maximal_loop_sweep",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
