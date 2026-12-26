"""Mass-metered inlet allocation on fixed-capacity MPM particle records."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_inlet_spawn",
    summary="Mass-metered MPM inlets that release particles into fixed-capacity records from cyclic samples.",
    reference=("State", "Inlets", "Result", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
