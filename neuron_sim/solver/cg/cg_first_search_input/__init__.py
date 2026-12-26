"""First CG search direction and its constraint-row slopes from the evaluated starts, without taking a step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cg_first_search_input",
    summary="First CG search direction and its constraint-row slopes from the evaluated starts.",
    reference=("cg_first_search_input",),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
