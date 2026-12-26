"""Apply a signed two-axis TGS impulse increment at a contact."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_apply_tangent",
    summary="Apply a signed two-axis TGS tangent impulse increment and return the updated tangent speed.",
    reference=("tgs_apply_tangent",),
    kernel=("build", "BINDING", "emit", "tgs_apply_tangent"),
    static=(),
    host=(),
    device_entry="tgs_apply_tangent",
    status="chip",
    internal=False,
)
