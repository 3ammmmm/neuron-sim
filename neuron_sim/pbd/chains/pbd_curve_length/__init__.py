"""Sequential XPBD projection of total polyline lengths."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_curve_length",
    summary="Sequential XPBD projection of each open or closed polyline's total length toward a rest length.",
    reference=("CurveLengthStep", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
