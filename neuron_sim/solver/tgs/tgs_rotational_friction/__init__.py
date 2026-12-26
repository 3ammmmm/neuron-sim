"""Substepped torque friction for persistent rigid contacts."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_rotational_friction",
    summary="Substepped twist and rolling friction impulses and attitudes for persistent rigid contacts.",
    reference=("RotationalTrace", "advance"),
    kernel=("build", "RotationalTrace", "BINDING", "emit", "advance"),
    static=(),
    host=(),
    device_entry="advance",
    reference_entry="advance",
    status="simulator",
    internal=False,
)
