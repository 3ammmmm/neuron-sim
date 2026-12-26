"""Sequential PBD displacement ties for nonmatching edges and faces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_hanging_nodes",
    summary="Runtime edge/face ties with ordered, resident PBD updates.",
    reference=("HangingNodes", "pbd_hanging_nodes"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
