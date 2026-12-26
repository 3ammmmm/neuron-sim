"""World-space triplanar projection of color and normal mip chains."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="texture_triplanar",
    summary="Samples color and normal mip chains along three world-axis projections and blends them by the surface normal.",
    reference=("TriplanarSample", "sample_texture_triplanar"),
    kernel=("build", "TriplanarSample", "BINDING", "bind", "execute_ops", "emit", "sample_texture_triplanar"),
    static=(),
    host=(),
    device_entry="sample_texture_triplanar",
    status="simulator",
    internal=False,
    reference_entry="sample_texture_triplanar",
)
