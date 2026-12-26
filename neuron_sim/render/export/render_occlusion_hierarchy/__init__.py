"""Same-frame depth pyramid, conservative box tests and stable instance submission."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_occlusion_hierarchy",
    summary="Same-frame depth pyramid occlusion test and stable submission of surviving instances.",
    reference=("RenderOcclusion", "build_depth_hierarchy", "render_occlusion_hierarchy"),
    kernel=("build", "BINDING", "Frame", "Submission", "OcclusionSpec", "bind", "OcclusionKernel", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
)
