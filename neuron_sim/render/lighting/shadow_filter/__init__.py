"""Four-tap percentage-closer filtering of world points projected into light-space depth maps."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="shadow_filter",
    summary="Four-tap percentage-closer filtering of world points projected into light-space depth maps.",
    reference=("ShadowFilter", "shadow_filter"),
    kernel=("build", "BINDING", "FilterSpec", "ShadowFilter", "bind", "emit", "shadow_filter"),
    static=(),
    host=(),
    device_entry="shadow_filter",
    status="simulator",
    internal=False,
)
