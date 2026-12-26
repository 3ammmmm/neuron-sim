"""Sequential moving-plane contact on an MPM grid."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_grid_boundary",
    summary="Sequential moving-plane contact with Coulomb friction and per-plane reaction on an MPM grid.",
    reference=("mpm_grid_boundary",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
