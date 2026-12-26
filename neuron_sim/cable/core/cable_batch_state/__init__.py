"""Restore a batch of sparse cable grids and advance relaxation on the restored state."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_batch_state",
    summary="Restore a batch of sparse cable grids and advance relaxation on the restored state.",
    reference=("Binding", "State", "Response", "empty", "reset", "restore", "run"),
    kernel=("build", "BINDING", "Frame", "emit", "bind", "unpack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
