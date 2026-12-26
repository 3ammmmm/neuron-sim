"""World-space contact normal velocity for one TGS substep."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_normal_velocity",
    summary="World-space contact normal velocity for one TGS substep.",
    reference=("tgs_normal_velocity",),
    kernel=("build", "BINDING", "emit", "tgs_normal_velocity"),
    static=(),
    host=(),
    device_entry="tgs_normal_velocity",
    status="chip",
    internal=False,
)
