"""Simultaneous directional velocity constraints on occupied MPM nodes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_velocity_constraints",
    summary="Joint projection of nodal MPM velocities onto several directional wall constraints with conflict detection.",
    reference=("Projection", "mpm_velocity_constraints"),
    kernel=("build", "BINDING", "Projection", "ProjectionData", "EPS", "Model", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
