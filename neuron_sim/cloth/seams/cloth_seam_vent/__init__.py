"""Pressure feedback from failed cloth stitches at the current geometry."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_seam_vent",
    summary="Gas leakage through the gaps of failed cloth stitches between chambers, with pressure loads on the shell.",
    reference=("ClothSeamVent", "cloth_seam_vent"),
    kernel=("build", "emit"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
