"""Dynamic StVK and tension-only fiber response on resident MPM particle rows."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_fiber_stress",
    summary="Dynamic StVK and tension-only fiber response on resident MPM particle rows.",
    reference=("MpmFiberStress", "mpm_fiber_stress"),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
