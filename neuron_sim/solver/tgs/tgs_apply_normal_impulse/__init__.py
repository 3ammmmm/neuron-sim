"""Apply one TGS normal impulse change to a pair of rigid bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_apply_normal_impulse",
    summary="Apply a signed TGS normal impulse change to the velocities of a pair of rigid bodies.",
    reference=("tgs_apply_normal_impulse",),
    kernel=("build", "BINDING", "emit", "tgs_apply_normal_impulse"),
    static=(),
    host=(),
    device_entry="tgs_apply_normal_impulse",
    status="chip",
    internal=False,
)
