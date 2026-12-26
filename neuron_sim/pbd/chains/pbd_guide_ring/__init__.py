"""Radial PBD limits at tracked crossings of moving guide planes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_guide_ring",
    summary="Radial ring limits at the tracked crossing of open chains with moving guide planes, with guide reactions.",
    reference=("GuideRing", "pbd_guide_ring"),
    kernel=("build", "GuideRing", "BINDING", "emit", "pbd_guide_ring"),
    static=(),
    host=(),
    device_entry="pbd_guide_ring",
    status="simulator",
    internal=False,
)
