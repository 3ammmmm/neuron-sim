"""Fixed-slot contact motion and signed pair work over continuous contact intervals."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_slip_view",
    summary="Fixed-slot contact motion and signed pair work, with private history ports.",
    reference=("PairWork", "ContactSlipView", "stalled_rows", "hold_rows", "contact_slip_view"),
    kernel=("build", "BINDING", "PairWork", "ContactSlipView", "emit", "pack", "unpack", "contact_slip_view"),
    static=(),
    host=(),
    device_entry="contact_slip_view",
    status="simulator",
    internal=False,
)
