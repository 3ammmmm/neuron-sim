"""Next Newton direction for one friction-loss row at the committed point."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="newton_friction_next_direction",
    summary="Next Newton direction for one friction-loss row from the final line-search bracket.",
    reference=("newton_friction_next_direction",),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)
