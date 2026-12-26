"""Budgeted regional Jacobi scans of rigid and compliant distance constraints."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_region_iterations",
    summary="Fixed-cap, lane-local regional XPBD scheduling and Jacobi projection.",
    reference=("RegionIterations", "pbd_region_iterations"),
    kernel=("build", "Model", "RegionIterations", "BINDING", "emit", "prepare", "unpack", "pbd_region_iterations"),
    static=(),
    host=(),
    device_entry="pbd_region_iterations",
    status="simulator",
    internal=False,
)
