"""Rebuild batched sleep islands from the current undirected graph."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sleep_island_remap",
    summary="Rebuild batched sleep islands from the current undirected graph, keeping per-body timers.",
    reference=("SleepRemap", "run"),
    kernel=("build", "SleepRemap", "BINDING", "execute_ops", "emit", "bind", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
