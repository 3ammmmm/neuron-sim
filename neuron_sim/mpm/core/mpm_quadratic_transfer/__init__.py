"""Environment-local quadratic PIC transfer with runtime addressing and node-owned scatter."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_quadratic_transfer",
    summary="Environment-local quadratic PIC transfer with runtime addressing and node-owned scatter.",
    reference=("Transfer", "run"),
    kernel=("build", "BINDING", "Grid", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
