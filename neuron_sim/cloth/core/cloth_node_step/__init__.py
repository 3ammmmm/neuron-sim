"""Assemble cloth loads and commit one semi-implicit Euler step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_node_step",
    summary="Assemble cloth loads and commit one semi-implicit Euler step.",
    reference=("ClothNodeStep", "cloth_node_step"),
    kernel=("build", "BINDING", "ClothNodeStep", "emit", "cloth_node_step"),
    static=(),
    host=(),
    device_entry="cloth_node_step",
    status="chip",
    internal=False,
)
