"""Unilateral XPBD projection along prescribed pulley paths."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_pulley_chain",
    summary="Unilateral compliant limit of each weighted pulley path length, with segment reactions.",
    reference=("PulleyChainStep", "pbd_pulley_chain"),
    kernel=("build", "BINDING", "PulleyChainStep", "emit", "frame", "pbd_pulley_chain"),
    static=(),
    host=(),
    device_entry="pbd_pulley_chain",
    status="simulator",
    internal=False,
)
