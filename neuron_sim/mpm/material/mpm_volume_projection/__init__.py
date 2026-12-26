"""Material-local MPM volume projection over a runtime particle stencil."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_volume_projection",
    summary="Material-local MPM volume projection over a runtime particle stencil.",
    reference=("VolumeProjectionResult", "mpm_volume_projection"),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
