"""Site rangefinder sensors and height, lidar and depth scan queries."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="range_scan",
    summary="Site rangefinder sensors and height, lidar and depth scan queries on current world poses.",
    reference=("run", "scan"),
    kernel=("build", "emit", "sbuf_bytes", "resident_leaf", "build_resident", "build_scan", "scan_leaf"),
    static=("STAGES", "POSE", "BINDING", "SCAN", "channels", "Pattern", "grid", "angles"),
    host=("scan_extension", "rangefinder", "height_scan", "lidar", "depth_camera"),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
