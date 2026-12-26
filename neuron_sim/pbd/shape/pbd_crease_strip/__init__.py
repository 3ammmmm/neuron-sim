"""One continuous total-turn constraint on an ordered strip per environment."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_crease_strip",
    summary="Resident XPBD projection of one integrated, oriented crease per environment.",
    reference=("CreaseStripStep", "pbd_crease_strip"),
    kernel=("build", "BINDING", "Model", "CreaseStripStep", "emit", "prepare", "unpack", "pbd_crease_strip"),
    static=(),
    host=(),
    device_entry="pbd_crease_strip",
    status="simulator",
    internal=False,
)
