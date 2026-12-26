"""Merge declared joints into the live graph and commit one maximal-coordinate sleep step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="loop_sleep_transition",
    summary="Rebuilds the live joint graph from declared joints and commits one sleep step.",
    reference=("Transition", "run"),
    kernel=("build", "Transition", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
