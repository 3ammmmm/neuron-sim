"""MPM nodal velocity update between particle transfers."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_grid_update",
    summary="Standalone MPM nodal velocity update, with runtime gravity and timestep.",
    reference=("mpm_grid_update",),
    kernel=("build", "BINDING", "emit"),
    static=("MASS_FLOOR", "MARGIN", "floor", "mass_floor"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
