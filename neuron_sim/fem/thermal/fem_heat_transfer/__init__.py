"""Explicit heat balance on a reference mesh of linear tetrahedra."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_heat_transfer",
    summary="Explicit heat balance on a reference mesh of linear tetrahedra.",
    reference=("FemHeatTransfer", "fem_heat_transfer"),
    kernel=("build", "FemHeatTransfer", "BINDING", "emit", "HeatKernel", "fem_heat_transfer"),
    static=(),
    host=(),
    device_entry="fem_heat_transfer",
    status="simulator",
    internal=False,
)
