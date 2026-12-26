"""Read one tendon's recorded path from the packed path tables."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tendon_path_slice",
    summary="One tendon's ordered object ids and world positions from the packed path tables.",
    reference=("tendon_path_slice",),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
