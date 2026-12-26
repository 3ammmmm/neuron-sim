"""Touch sensor segment binding, stage registration and static normal-force row ranges."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="touch_sensor",
    summary="Touch sensor segment binding, acceleration-stage registration and static normal-force row ranges.",
    reference=(),
    kernel=(),
    static=("BINDING", "normal_rows"),
    host=("FAMILIES",),
    device_entry=None,
    status="chip",
    internal=False,
)
