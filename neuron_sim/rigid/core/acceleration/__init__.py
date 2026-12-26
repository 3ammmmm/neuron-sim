"""Non-constraint generalized force and the smooth acceleration it produces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="acceleration",
    summary="Unconstrained generalized force and acceleration from the factored mass matrix.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("BINDING",),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
