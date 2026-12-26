"""Per-body impulse memory and island sleep transitions."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sleep_impulse_memory",
    summary="Accumulate decaying per-body impulse memory and decide island sleep transitions from it.",
    reference=("History", "MemoryResult", "run"),
    kernel=("build", "BINDING", "History", "MemoryResult", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
