"""Velocity-level compliant coupling of an MPM grid and PBD material points."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_pbd_exchange",
    summary="Ordered compliant impulse exchange between a runtime MPM grid stencil and bound PBD particles.",
    reference=("Exchange", "mpm_pbd_exchange"),
    kernel=("build", "BINDING", "ExchangeData", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)
