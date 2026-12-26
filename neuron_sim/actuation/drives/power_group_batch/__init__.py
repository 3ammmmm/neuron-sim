"""Identity-based DC supply groups with history claims and single-step energy accounts."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="power_group_batch",
    summary="DC supply groups matched by runtime identity, inheriting history and settling motor power in one step.",
    reference=("PowerGroupState", "PowerGroupResult", "run"),
    kernel=("build", "PowerGroupState", "BusResult", "PowerGroupResult", "BINDING", "GroupSpec", "bind", "emit",
            "unpack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
