"""Conservative heat exchange between paired tetrahedral boundary samples."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_interface_heat",
    summary="Conservative heat exchange between paired tetrahedral boundary samples.",
    reference=("InterfaceSide", "FemInterfaceHeat", "fem_interface_heat"),
    kernel=("build", "FemInterfaceHeat", "BINDING", "emit", "HeatKernel", "fem_interface_heat"),
    static=(),
    host=(),
    device_entry="fem_interface_heat",
    status="simulator",
    internal=False,
)
