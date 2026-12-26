"""Net contact wrenches on bodies from the solved contact rows of the constraint solve."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="postconstraint_contact_wrench",
    summary="Decode solved contact rows and add the net contact wrench of each contact to its two bodies.",
    reference=("postconstraint_contact_wrench",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
