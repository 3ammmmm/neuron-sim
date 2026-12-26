"""World-point Jacobians, joint-space mass matrix, gravity and velocity bias at the current state."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="dynamics_query",
    summary="Point Jacobians, mass matrix, gravity and velocity-dependent bias for one body point per environment.",
    reference=("run",),
    kernel=("build", "emit", "build_resident"),
    static=("STAGES", "BINDING", "STATE", "RESIDENT", "QUERY_SHAPES", "DERIVED", "Frame", "BodyFrame",
            "DynamicsQuery", "body_records", "resident_binding"),
    host=("extension", "query", "dynamics_query", "inverse_dynamics"),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
