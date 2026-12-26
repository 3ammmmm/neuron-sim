"""Shortest-arc interpolation and angular rates between located orientation samples."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="orientation_history_view",
    summary="Interpolate between two orientation samples on the shortest arc and report world and local rates.",
    reference=("OrientationHistoryView", "orientation_history_view"),
    kernel=("build", "BINDING", "OrientationHistoryView", "emit", "bind", "orientation_history_view"),
    static=(),
    host=(),
    device_entry="orientation_history_view",
    status="simulator",
    internal=False,
)
