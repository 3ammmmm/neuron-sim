"""Two-sided XPBD attachment of PBD particles to points on deforming cloth triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_cloth_anchor",
    summary="Jacobi XPBD attachment of PBD particles to material points on cloth triangles.",
    reference=("AnchorHistory", "AnchorStep", "pbd_cloth_anchor"),
    kernel=("build", "AnchorStep", "AnchorHistory", "emit", "pbd_cloth_anchor"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="pbd_cloth_anchor",
    status="simulator",
    internal=False,
)
