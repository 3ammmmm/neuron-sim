"""Indexed free-joint resets in the reference body's local frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="free_body_randomization",
    summary="Indexed free-joint position, orientation and velocity resets in the reference body's local frame.",
    reference=("free_body_randomization",),
    kernel=("build", "BINDING", "bind", "unpack", "free_body_randomization", "emit"),
    static=(),
    host=(),
    device_entry="free_body_randomization",
    status="simulator",
    internal=False,
)
