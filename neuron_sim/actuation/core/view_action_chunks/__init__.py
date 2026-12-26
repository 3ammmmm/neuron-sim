"""Per-episode control timelines with independently editable suffixes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="view_action_chunks",
    summary="Per-episode control timelines with editable suffixes, undo, reset and clock snapshots.",
    reference=("ActionView", "ActionChunks", "view_action_chunks"),
    kernel=("build", "ActionView", "BINDING", "emit", "ActionChunks", "view_action_chunks"),
    static=(),
    host=(),
    device_entry="view_action_chunks",
    status="simulator",
    internal=False,
)
