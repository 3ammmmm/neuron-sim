"""Fixed-capacity SPH outlet removal and inlet replenishment."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_open_boundary",
    summary="Remove particles past outlet planes and refill free slots from cyclic inlet records.",
    reference=("sph_open_boundary",),
    kernel=("build", "BINDING", "emit", "execute_ops", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
