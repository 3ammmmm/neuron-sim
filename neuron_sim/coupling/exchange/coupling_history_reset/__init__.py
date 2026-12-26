"""Environment-local claims of the preceding coupling history, without applying or rescaling any load."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="coupling_history_reset",
    summary="Environment-local claims of the preceding coupling history, without applying or rescaling any load.",
    reference=("run",),
    kernel=("build", "Spec", "bind", "emit", "execute", "run"),
    static=("STAGES", "EMPTY", "CableHistory", "Result", "BINDING"),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
