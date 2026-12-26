"""Fixed-budget TGS contact sweeps over shared maximal-coordinate bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_contact_step",
    summary="Advance one step of TGS contact sweeps over shared bodies and record substep traces.",
    reference=("ContactTrace", "tgs_contact_step"),
    kernel=("build", "ContactTrace", "BINDING", "emit", "tgs_contact_step"),
    static=(),
    host=(),
    device_entry="tgs_contact_step",
    status="chip",
    internal=False,
)
