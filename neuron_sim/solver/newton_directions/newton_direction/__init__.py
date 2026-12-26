"""Newton direction for independent SPD systems, using resident Cholesky tiles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="newton_direction",
    summary="Newton search direction of a batch of symmetric positive definite systems.",
    reference=("newton_direction",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
