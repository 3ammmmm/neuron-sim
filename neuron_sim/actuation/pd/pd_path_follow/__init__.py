"""Implicit lateral tracking of an open polyline with unilateral end stops."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_path_follow",
    summary="Resident polyline claim and implicit lateral drive with unilateral end stops.",
    reference=("PathResult", "step"),
    kernel=("build", "BINDING", "PathResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    reference_entry="step",
    status="simulator",
    internal=False,
)
