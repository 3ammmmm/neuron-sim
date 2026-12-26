"""One maximal-coordinate sleep decision, solve boundary and history commit."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sleep_step",
    summary="One maximal-coordinate sleep decision, wake propagation and history commit per frame.",
    reference=("run",),
    kernel=("build", "emit"),
    static=("STAGES", "FIELDS", "BINDING"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
