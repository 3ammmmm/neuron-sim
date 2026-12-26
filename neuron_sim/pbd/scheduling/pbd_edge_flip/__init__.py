"""Oriented surface edge flips followed by a compliant distance sweep."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_edge_flip",
    summary="Runtime oriented surface edits and a resident compliant distance sweep.",
    reference=("EdgeFlipStep", "pbd_edge_flip"),
    kernel=("build", "BINDING", "Model", "EdgeFlipStep", "emit", "bind", "unpack", "pbd_edge_flip"),
    static=(),
    host=(),
    device_entry="pbd_edge_flip",
    status="simulator",
    internal=False,
)
