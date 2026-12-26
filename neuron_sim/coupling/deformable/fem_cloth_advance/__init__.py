"""Advance one domain of a combined FEM and cloth simulation through its local ports."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_cloth_advance",
    summary="Advance one domain of a combined FEM and cloth simulation through its local ports.",
    reference=("BINDING", "run"),
    kernel=("build", "BINDING"),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
    pattern="segment",
)
