"""World-space diffuse lighting of surface points by spot, directional and point lights."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="lighting_diffuse",
    summary="World-space diffuse lighting of surface points by spot, directional and point lights.",
    reference=("run",),
    kernel=("build", "BINDING", "emit", "DiffuseKernel", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
