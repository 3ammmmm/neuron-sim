"""Batched action shaping by acceleration, rate and amplitude limits."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="action_slew_profile",
    summary="Runtime action limits with two frames of executed control history.",
    reference=("AMPLITUDE", "RATE", "ACCELERATION", "HELD", "SlewResult", "run"),
    kernel=("build", "BINDING", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
    build_arguments=(("m", "ctrl.shape[1]"),),
)
