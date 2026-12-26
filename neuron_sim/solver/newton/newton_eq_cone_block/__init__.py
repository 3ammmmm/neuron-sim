"""One Newton trial curvature: raw mass plus one cone and the active equality rows."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="newton_eq_cone_block",
    summary="Newton matrix of one trial from the raw mass, one elliptic contact and the active equality rows.",
    reference=("eq_cone_block",),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)
