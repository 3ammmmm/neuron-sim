"""Two-material MPM transfer with local inelastic Coulomb contact on the grid."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_multimaterial",
    summary="Two-material MPM scatter, inelastic Coulomb grid contact and PIC velocity transfer.",
    reference=("mpm_multimaterial",),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
