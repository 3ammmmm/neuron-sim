"""Current-frame geometry for external renderers."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_deformed_mesh",
    summary="World positions, unit normals and bounds of one deforming external mesh per environment.",
    reference=("RenderDeformedMesh", "render_deformed_mesh"),
    kernel=("build", "RenderDeformedMesh", "BINDING", "emit", "MeshKernel", "render_deformed_mesh"),
    static=(),
    host=(),
    device_entry="render_deformed_mesh",
    status="simulator",
    internal=False,
)
