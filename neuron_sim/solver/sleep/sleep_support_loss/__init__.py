"""Two-frame support reachability from fixed roots through runtime contact slots."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sleep_support_loss",
    summary="Wakes sleeping bodies whose directed load path to a fixed root disappears between two contact frames.",
    reference=("SupportHistory", "SupportLoss", "run"),
    kernel=("build", "BINDING", "Spec", "SupportHistory", "SupportLoss", "execute_ops", "emit", "bind", "unpack",
            "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
