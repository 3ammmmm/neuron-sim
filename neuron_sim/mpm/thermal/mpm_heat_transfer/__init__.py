"""One explicit, conservative thermal step on a finite Cartesian MPM grid."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_heat_transfer",
    summary="One explicit, conservative thermal step on a finite Cartesian MPM grid.",
    reference=("HeatTransfer", "run"),
    kernel=("build", "BINDING", "HeatData", "HeatTransfer", "Grid", "emit", "execute_ops", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
