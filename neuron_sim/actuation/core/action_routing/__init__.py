"""Policy actions routed, scaled and merged into batched scalar control slots."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="action_routing",
    summary="Runtime action scaling and ordered reduction of actions into control slots.",
    reference=("Route", "Slot", "action_routing"),
    kernel=("build", "MODES", "BINDING", "model", "bind", "emit", "action_routing"),
    static=(),
    host=(),
    device_entry="action_routing",
    status="simulator",
    internal=False,
)
