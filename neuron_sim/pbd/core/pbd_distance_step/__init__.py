"""Batched PBD distance step with simultaneous constraint updates."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_distance_step",
    summary="One PBD step of prediction, Jacobi distance projections with gathered sums and velocity recovery.",
    reference=("DistanceStep", "pbd_distance_step"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
