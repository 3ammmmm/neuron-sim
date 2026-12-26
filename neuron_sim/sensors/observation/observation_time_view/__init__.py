"""Asynchronous scalar observations read at one query time from fixed-capacity rings."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="observation_time_view",
    summary="Read asynchronous scalar channels at one query time per environment, held or interpolated.",
    reference=("ObservationTimeView", "observation_time_view"),
    kernel=("build", "BINDING", "ViewData", "Layout", "ObservationTimeView", "emit", "prepare", "unpack",
            "observation_time_view"),
    static=(),
    host=(),
    device_entry="observation_time_view",
    status="simulator",
    internal=False,
)
