"""One load-weighted rigid-slip correction per supplied contact patch."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="noslip_patch_motion",
    summary="One load-weighted rigid-slip correction per supplied contact patch.",
    reference=("noslip_patch_motion",),
    kernel=("build", "BINDING", "emit", "noslip_patch_motion"),
    static=(),
    host=(),
    device_entry="noslip_patch_motion",
    status="simulator",
    internal=False,
)
