"""Native convex contacts of one cylinder pair, up to four per pair."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="native_cylinder_pair",
    summary="Native convex contacts of one cylinder pair, up to four per pair.",
    reference=("native_cylinder_pair",),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
