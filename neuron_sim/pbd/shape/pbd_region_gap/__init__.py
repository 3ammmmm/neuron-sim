"""Signed XPBD gap limits between pairs of weighted particle regions."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_region_gap",
    summary="Resident signed gap projection for dynamic pairs of weighted regions.",
    reference=("RegionGap", "pbd_region_gap"),
    kernel=("build", "Model", "RegionGap", "BINDING", "emit", "prepare", "unpack", "pbd_region_gap"),
    static=(),
    host=(),
    device_entry="pbd_region_gap",
    status="simulator",
    internal=False,
)
