"""Two-sided pressure integration on current, oriented cloth triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_hydrostatic",
    summary="Two-sided hydrostatic pressure loads, totals and support reactions on oriented cloth triangles.",
    reference=("ClothHydrostatic", "cloth_hydrostatic"),
    kernel=("build", "ClothHydrostatic", "BINDING", "emit", "cloth_hydrostatic"),
    static=(),
    host=(),
    device_entry="cloth_hydrostatic",
    status="simulator",
    internal=False,
)
