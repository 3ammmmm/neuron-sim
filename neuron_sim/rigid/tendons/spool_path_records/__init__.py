"""Path records of one spool run: the wrap objects, world points and record count per environment."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="spool_path_records",
    summary="Path records of one spool run: wrap objects, world points and record count.",
    reference=("spool_path_records",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
