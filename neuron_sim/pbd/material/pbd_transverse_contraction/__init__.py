"""Coupled XPBD contraction along two transverse tetrahedral material axes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_transverse_contraction",
    summary="Two-row XPBD projection tying transverse stretch to axial stretch in a tetrahedral material frame.",
    reference=("TransverseContractionStep", "pbd_transverse_contraction"),
    kernel=("build", "BINDING", "TransverseContractionStep", "emit", "prepare", "pbd_transverse_contraction"),
    static=(),
    host=(),
    device_entry="pbd_transverse_contraction",
    status="simulator",
    internal=False,
)
