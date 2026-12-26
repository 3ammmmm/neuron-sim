"""Fixed-size moving window on a stationary quadratic APIC lattice."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_grid_recenter",
    summary="Recenter a fixed-size quadratic APIC window on the particles and transfer without advection.",
    reference=("RecenteredGrid", "run"),
    kernel=("build", "BINDING", "GridData", "RecenteredGrid", "Grid", "emit", "prepare", "finish", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
