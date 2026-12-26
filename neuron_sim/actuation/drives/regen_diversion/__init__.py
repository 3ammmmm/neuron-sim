"""Shared regenerative braking buses with a charge sink and a thermal dump load."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="regen_diversion",
    summary="Settle regenerative braking power on shared buses into storage, a dump load and supply.",
    reference=("DiversionResult", "run"),
    kernel=("build", "BINDING", "DiversionSpec", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
)
