"""Follower pressure and its directional derivative on oriented triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_pressure_tangent",
    summary="Follower pressure nodal forces and their analytic directional derivative on oriented triangles.",
    reference=("FemPressureTangent", "fem_pressure_tangent"),
    kernel=("build", "FemPressureTangent", "BINDING", "emit", "PressureKernel", "fem_pressure_tangent"),
    static=(),
    host=(),
    device_entry="fem_pressure_tangent",
    status="simulator",
    internal=False,
)
