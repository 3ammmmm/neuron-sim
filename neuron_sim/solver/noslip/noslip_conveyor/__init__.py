"""Fixed-load sliding correction for contacts between moving surfaces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="noslip_conveyor",
    summary="Fixed-load sliding correction for contacts between moving surfaces.",
    reference=("ConveyorResult", "noslip_conveyor"),
    kernel=("build", "ConveyorResult", "BINDING", "emit", "noslip_conveyor"),
    static=(),
    host=(),
    device_entry="noslip_conveyor",
    status="simulator",
    internal=False,
)
