"""Newton matrix contribution of active equality rows."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="newton_equality_curvature",
    summary="Add weighted outer products of active equality rows to the dense Newton matrix.",
    reference=("equality_curvature",),
    kernel=("build", "BINDING", "execute_ops", "emit_equality_curvature"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
