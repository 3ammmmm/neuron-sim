"""Coupled velocity projection for rigid, tetrahedral and cable anchors."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="rigid_fem_cable_joint",
    summary="Coupled velocity projection joining rigid bodies, embedded FEM points and cable nodes.",
    reference=("JointResult", "run"),
    kernel=("build", "JointResult", "BINDING", "Spec", "emit", "bind", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
