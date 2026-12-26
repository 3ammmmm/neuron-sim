"""Semi-implicit integration of independent cable nodes from the current frame's total force."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_node_step",
    summary="Semi-implicit integration of independent cable nodes from the current frame's total force.",
    reference=("CableNodeStep", "run"),
    kernel=("build", "CableNodeStep", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
