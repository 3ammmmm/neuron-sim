"""Route retained height-field capsule contacts to their reserved candidate intervals."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="hfield_capsule_scatter",
    summary="Route retained height-field capsule contacts to their reserved candidate intervals.",
    reference=("scatter",),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)
