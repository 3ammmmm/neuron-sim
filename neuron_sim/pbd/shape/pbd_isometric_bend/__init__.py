"""Isometric bending with a fixed reference cotangent stencil per hinge."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_isometric_bend",
    summary="Resident Jacobi XPBD projection with per-environment reference hinge operators.",
    reference=("IsometricBendStep", "pbd_isometric_bend"),
    kernel=("build", "Model", "IsometricBendStep", "BINDING", "emit", "prepare", "pbd_isometric_bend"),
    static=(),
    host=(),
    device_entry="pbd_isometric_bend",
    status="simulator",
    internal=False,
)
