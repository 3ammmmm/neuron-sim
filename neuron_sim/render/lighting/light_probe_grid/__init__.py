"""First-order directional lighting on a regular world-space lattice."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="light_probe_grid",
    summary="First-order directional lighting sampled from a regular world-space probe lattice.",
    reference=("light_probe_grid",),
    kernel=("build", "BINDING", "ProbeSpec", "bind", "emit", "light_probe_grid"),
    static=(),
    host=(),
    device_entry="light_probe_grid",
    status="simulator",
    internal=False,
)
