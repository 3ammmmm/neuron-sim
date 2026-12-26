"""Tendon and actuator velocities from batched transmission Jacobians."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="velocity",
    summary="Tendon and actuator velocities from the transmission Jacobians and joint velocities.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("BINDING",),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
