"""Normal impulse response at two world-space TGS anchors."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_normal_mass",
    summary="Normal impulse response and effective mass at two world-space TGS anchors.",
    reference=("tgs_normal_mass",),
    kernel=("build", "BINDING", "emit", "tgs_normal_mass"),
    static=(),
    host=(),
    device_entry="tgs_normal_mass",
    status="chip",
    internal=False,
)
