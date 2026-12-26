"""Exact zero-order-hold response of batched second-order drives."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="actuator_second_order",
    summary="One exact zero-order-hold step of second-order drives and their force through the moment rows.",
    reference=("DriveResult", "run"),
    kernel=("build", "BINDING", "emit", "bind"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
    build_arguments=(("nu", "act.shape[1]"), ("nv", "actuator_moment.shape[2]")),
)
