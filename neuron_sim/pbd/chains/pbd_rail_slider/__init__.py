"""Compliant material points sliding on ordered, moving particle polylines."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_rail_slider",
    summary="Compliant projection of weighted material points onto the nearest segment of moving particle rails.",
    reference=("RailSlider", "pbd_rail_slider"),
    kernel=("build", "RailSlider", "BINDING", "emit", "pbd_rail_slider"),
    static=(),
    host=(),
    device_entry="pbd_rail_slider",
    status="simulator",
    internal=False,
)
