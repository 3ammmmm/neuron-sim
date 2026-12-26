"""Unilateral normal impulse update for one TGS substep."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_normal_impulse",
    summary="Unilateral normal impulse update for one TGS substep.",
    reference=("tgs_normal_impulse",),
    kernel=("build", "BINDING", "emit", "tgs_normal_impulse"),
    static=(),
    host=(),
    device_entry="tgs_normal_impulse",
    status="chip",
    internal=False,
)
