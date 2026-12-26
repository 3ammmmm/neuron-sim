"""World-frame mass, centre of mass and momentum of overlapping rigid body groups."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="body_group_momentum",
    summary="Compute mass, centre of mass, linear and angular momentum of overlapping rigid body groups.",
    reference=("body_group_momentum",),
    kernel=("build", "BINDING", "execute_ops", "emit", "bind", "body_group_momentum"),
    static=(),
    host=(),
    device_entry="body_group_momentum",
    status="simulator",
    internal=False,
)
