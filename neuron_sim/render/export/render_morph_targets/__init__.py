"""Sparse bind-space morphing with resident, frame-independent mesh records."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_morph_targets",
    summary="Sparse bind-space morph target blending with normalized normals and local bounds.",
    reference=("RenderMorphTargets", "render_morph_targets"),
    kernel=("build", "BINDING", "RenderMorphTargets", "MorphSpec", "bind", "MorphKernel", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
)
