"""Split-velocity point closure on a static maximal-coordinate graph."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_loop_drift",
    summary="Split-velocity PGS drift correction for point closures in maximal coordinates.",
    reference=("LoopDriftResult", "pgs_loop_drift"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
