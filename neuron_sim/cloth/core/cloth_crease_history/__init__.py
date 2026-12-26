"""Rate-independent plastic cloth hinges with angular damping."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_crease_history",
    summary="Rate-independent plastic cloth hinges with angular damping.",
    reference=("ClothCreaseHistory", "cloth_crease_history"),
    kernel=("build", "ClothCreaseHistory", "BINDING", "emit", "prepare", "cloth_crease_history"),
    static=(),
    host=(),
    device_entry="cloth_crease_history",
    status="chip",
    internal=False,
)
