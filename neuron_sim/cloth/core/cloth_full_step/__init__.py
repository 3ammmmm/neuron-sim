"""One cloth step from a static reference mesh and a single state snapshot."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_full_step",
    summary="One cloth step from a static reference mesh and a single state snapshot.",
    reference=("cloth_full_step",),
    kernel=("build", "BINDING", "emit", "cloth_full_step"),
    static=(),
    host=(),
    device_entry="cloth_full_step",
    status="simulator",
    internal=False,
)
