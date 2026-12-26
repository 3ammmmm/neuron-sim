"""Implicit joint drives with homogeneous constraints on velocity changes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_constraint_projection",
    summary="Implicit joint PD restricted to velocity changes that satisfy homogeneous constraint rows.",
    reference=("step",),
    kernel=("build", "BINDING", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
)
