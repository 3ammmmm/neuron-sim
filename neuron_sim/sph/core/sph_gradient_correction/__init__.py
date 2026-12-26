"""First-order SPH gradient correction on a supplied undirected pair list."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_gradient_correction",
    summary="SPH moment matrices, their inverses and first-order scalar and vector gradients.",
    reference=("correct",),
    kernel=("build", "BINDING", "execute_ops", "emit", "correct"),
    static=(),
    host=(),
    device_entry="correct",
    status="simulator",
    internal=False,
)
