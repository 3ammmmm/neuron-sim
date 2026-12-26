"""Compliant stitches between material samples on two reference polylines."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_curve_stitch",
    summary="Ordered compliant vector stitches between arc-length samples of two reference polylines.",
    reference=("CurveStitch", "pbd_curve_stitch"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
