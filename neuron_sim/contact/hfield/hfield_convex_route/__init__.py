"""Route supplied height-field/convex contacts into their reserved candidate intervals."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="hfield_convex_route",
    summary="Route supplied height-field/convex contacts into their reserved candidate intervals without compaction.",
    reference=("route",),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)
