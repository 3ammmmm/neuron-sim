"""Batched inverse of a speed-dependent piecewise linear drive map."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_inverse_map",
    summary="Inverts a speed-dependent piecewise linear drive map to the control that best reaches a torque target.",
    reference=("InverseResult", "run"),
    kernel=("build", "BINDING", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
    build_arguments=(("nu", "previous.shape[1]"), ("ns", "speed.shape[2]"), ("nc", "command.shape[2]")),
)
