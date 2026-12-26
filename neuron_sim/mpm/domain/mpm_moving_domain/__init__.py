"""Moving-frame finite-domain MPM transfer by half-space intersections."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_moving_domain",
    summary="Moving-frame finite-domain particle transfer by parallel half-space intersections.",
    reference=("Transfer", "run"),
    kernel=("build", "emit", "execute_ops"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
