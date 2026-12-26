"""Batched FEM snapshots: restore by stable identity and advance mixed elements by one step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_batch_state",
    summary="Restore batched FEM snapshots by stable identity and advance their elements and nodes by one step.",
    reference=("FIELDS", "FemBatch", "BINDING", "make_state", "restore", "FemStep", "step"),
    kernel=("build", "FemStep", "BINDING", "emit", "BatchKernel"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
