"""Fused PBD prediction, Jacobi cosine projections and velocity recovery."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_angle_step",
    summary="One PBD step of prediction, Jacobi cosine projections on particle triples and velocity recovery.",
    reference=("AngleStep", "pbd_angle_step"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
