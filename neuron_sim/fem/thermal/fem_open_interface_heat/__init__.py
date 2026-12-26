"""Explicit heat exchange across pre-bound, opening FEM interfaces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_open_interface_heat",
    summary="Explicit heat exchange across pre-bound, opening FEM interfaces.",
    reference=("BoundHeatSide", "FemOpenInterfaceHeat", "fem_open_interface_heat"),
    kernel=("build", "BINDING", "FemOpenInterfaceHeat", "emit", "HeatKernel", "fem_open_interface_heat"),
    static=(),
    host=(),
    device_entry="fem_open_interface_heat",
    status="simulator",
    internal=False,
)
