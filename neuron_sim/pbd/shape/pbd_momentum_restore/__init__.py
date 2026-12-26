"""Constrained momentum recovery from a post-projection particle snapshot."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_momentum_restore",
    summary="Device-side constrained momentum recovery for independent particle snapshots.",
    reference=("MomentumRestore", "pbd_momentum_restore"),
    kernel=("build", "BINDING", "MomentumRestore", "execute_ops", "emit", "pbd_momentum_restore"),
    static=(),
    host=(),
    device_entry="pbd_momentum_restore",
    status="simulator",
    internal=False,
)
