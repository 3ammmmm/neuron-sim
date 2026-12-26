"""Compliant ties between paired FEM boundary points."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_interface_tie",
    summary="Evaluate area-integrated compliant ties between paired surface points of two FEM volumes.",
    reference=("InterfaceSide", "FemInterfaceTie", "fem_interface_tie"),
    kernel=("build", "InterfaceSide", "FemInterfaceTie", "BINDING", "emit", "TieKernel", "prepare",
            "fem_interface_tie"),
    static=(),
    host=(),
    device_entry="fem_interface_tie",
    status="simulator",
    internal=False,
)
