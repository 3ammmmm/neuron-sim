"""Advance one cloth snapshot in current storage order, with material-indexed loads."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_step_entry",
    summary="Advance one cloth snapshot in current storage order, with material-indexed loads.",
    reference=("BINDING", "run"),
    kernel=("build", "BINDING", "bind", "emit", "build_resident"),
    static=(),
    host=("bind_material",),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
