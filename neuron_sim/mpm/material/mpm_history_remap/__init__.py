"""Rotation-aware transfer of MPM material history with a plastic StVK force commit."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_history_remap",
    summary="Rotation-aware transfer of MPM material history and plastic StVK node-owned internal forces.",
    reference=("HistoryRemapResult", "mpm_history_remap"),
    kernel=("build", "BINDING", "HistoryRemapResult", "emit", "execute_ops", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
