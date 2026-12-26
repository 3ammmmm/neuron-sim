"""Batched Jacobi step for signed tetrahedral volume constraints."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_volume_step",
    summary="One PBD step of prediction, Jacobi projections of signed tetrahedral volumes and velocity recovery.",
    reference=("VolumeStep", "pbd_volume_step"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
