"""Conservative SPH heat conduction on neighbor slots with fixed reservoirs."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_heat_transport",
    summary="Conservative SPH heat conduction on neighbor slots with boundary heating and fixed reservoirs.",
    reference=("sph_heat_transport",),
    kernel=("build", "BINDING", "emit", "sph_heat_transport", "run"),
    static=(),
    host=(),
    device_entry="sph_heat_transport",
    status="simulator",
    internal=False,
)
