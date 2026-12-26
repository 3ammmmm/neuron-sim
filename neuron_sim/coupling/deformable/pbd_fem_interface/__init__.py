"""Vector XPBD ties between PBD material points and FEM surface faces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_fem_interface",
    summary="Jacobi XPBD projection tying PBD material points to points on FEM faces.",
    reference=("InterfaceStep", "pbd_fem_interface"),
    kernel=("build", "InterfaceStep", "emit", "pack", "pbd_fem_interface"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="pbd_fem_interface",
    status="simulator",
    internal=False,
)
