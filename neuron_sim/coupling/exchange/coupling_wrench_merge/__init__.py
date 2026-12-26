"""Merge of rigid-side reaction samples from the coupled media into per-body impulses and loads for one shared step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="coupling_wrench_merge",
    summary="Merge of rigid-side reaction samples from the coupled media into per-body impulses and loads for one shared step.",
    reference=("from_exchange", "run"),
    kernel=("build", "from_exchange", "emit", "bind", "unpack", "run"),
    static=("STAGES", "Source", "Merge", "BINDING"),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
