"""Direct spotlight shading modulated by a bilinear projector pattern with percentage-closer shadows."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="projector_light",
    summary="Direct spotlight shading modulated by a bilinear projector pattern with percentage-closer shadows.",
    reference=("ProjectorLight", "projector_light"),
    kernel=("build", "BINDING", "ProjectorSpec", "ProjectorLight", "bind", "emit", "projector_light"),
    static=(),
    host=(),
    device_entry="projector_light",
    status="simulator",
    internal=False,
)
