"""External bind mesh, with fresh body poses on every launch."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_skinning",
    summary="Linear blend skinning of an external bind mesh from current rigid body poses.",
    reference=("RenderSkinning", "deform"),
    kernel=("build", "Mesh", "RenderSkinning", "BINDING", "SkinKernel", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    reference_entry="deform",
)
