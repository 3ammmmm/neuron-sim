"""State branching: copy selected Data rows from source to destination environments."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="state_branch",
    summary="Copy selected Data fields from source environments to distinct destination environments.",
    reference=("state_branch",),
    kernel=("build", "BINDING", "emit", "state_branch"),
    static=(),
    host=(),
    device_entry="state_branch",
    status="simulator",
    internal=False,
)
