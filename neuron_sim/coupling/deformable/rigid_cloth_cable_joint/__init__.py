"""Velocity projection at shared rigid, triangle and segment anchors."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="rigid_cloth_cable_joint",
    summary="Block Gauss-Seidel velocity projection joining rigid bodies, cloth triangles and cable segments.",
    reference=("JointResult", "run"),
    kernel=("build", "JointResult", "BINDING", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
