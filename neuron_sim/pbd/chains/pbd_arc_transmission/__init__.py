"""Compliant transmission across independently enabled polyline sections."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_arc_transmission",
    summary="XPBD projection of a signed weighted sum of polyline arc lengths toward a target per row.",
    reference=("ArcTransmissionStep", "pbd_arc_transmission"),
    kernel=("build", "ArcTransmissionStep", "BINDING", "emit", "pbd_arc_transmission"),
    static=(),
    host=(),
    device_entry="pbd_arc_transmission",
    status="simulator",
    internal=False,
)
