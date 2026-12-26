"""Batched hard PBD projections in static color order."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_colored_step",
    summary="Resident edge and area projections in static color order.",
    reference=("ColoredStep", "pbd_colored_step"),
    kernel=("build", "ColoredStep", "BINDING", "emit", "bind", "unpack", "pbd_colored_step"),
    static=(),
    host=(),
    device_entry="pbd_colored_step",
    status="simulator",
    internal=False,
)
