"""Place packed contact geometry records into the fixed slots chosen by the slot map."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="scatter_contact_geometry",
    summary="Write current-frame contact geometry records into the selected fixed slots.",
    reference=("scatter_contact_geometry",),
    kernel=("execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
    pattern="emitter",
)
