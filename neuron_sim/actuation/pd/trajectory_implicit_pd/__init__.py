"""Piecewise cubic trajectory tracking with coupled implicit PD."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="trajectory_implicit_pd",
    summary="Hermite trajectory sampling with feedforward and coupled implicit PD feedback.",
    reference=("step",),
    kernel=("build", "BINDING", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
)
