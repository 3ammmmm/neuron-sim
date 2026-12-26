"""Snapshots of selected bodies seen from a runtime-chosen moving reference body."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="relative_body_view",
    summary="Express positions, orientations and velocities of selected bodies in a moving reference frame.",
    reference=("RelativeBodyView", "relative_body_view"),
    kernel=("build", "BINDING", "ViewSpec", "RelativeBodyView", "bind", "emit", "relative_body_view"),
    static=(),
    host=(),
    device_entry="relative_body_view",
    status="simulator",
    internal=False,
)
