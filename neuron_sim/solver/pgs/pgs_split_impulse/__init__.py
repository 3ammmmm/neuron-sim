"""Fixed-budget split-impulse penetration correction on free bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_split_impulse",
    summary="Fixed-budget split-impulse penetration correction independent of physical motion.",
    reference=("pgs_split_impulse",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
