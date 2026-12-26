"""Piecewise linear attachments on a material-coordinate cable chain."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_distributed_mass",
    summary="Linear-density cable attachments with lumped node mass and per-slot momentum transfer.",
    reference=("CableDistributedMass", "run"),
    kernel=("build", "CableDistributedMass", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
