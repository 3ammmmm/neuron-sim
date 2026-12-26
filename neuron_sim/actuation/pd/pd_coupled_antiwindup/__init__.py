"""Joint implicit feedback and transmission-space integral recovery."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_coupled_antiwindup",
    summary="Coupled implicit PD with bounded allocation and transmission-space integral anti-windup.",
    reference=("Result", "step"),
    kernel=("build", "BINDING", "Result", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
