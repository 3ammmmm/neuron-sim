"""Base-step XPBD with independently clocked distance and signed-volume groups."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_multirate",
    summary="One resident XPBD base step. Groups share particles, not clocks or bindings.",
    reference=("RateGroup", "RateHistory", "MultirateStep", "pbd_multirate"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
