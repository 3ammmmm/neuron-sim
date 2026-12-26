"""Batched PBD step for unsigned triangle area constraints."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_area_step",
    summary="One PBD step of prediction, Jacobi projections of unsigned triangle areas and velocity recovery.",
    reference=("AreaStep", "pbd_area_step"),
    kernel=("build", "AreaStep", "BINDING", "emit", "pbd_area_step"),
    static=(),
    host=(),
    device_entry="pbd_area_step",
    status="simulator",
    internal=False,
)
