"""Batched five-row maximal-coordinate slider projection."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_slider",
    summary="Batched five-row maximal-coordinate slider projection.",
    reference=("SliderResult", "run"),
    kernel=("build", "BINDING", "SliderResult", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
