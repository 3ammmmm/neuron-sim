"""One SPH step with a fresh, capacity-limited cell search."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_fluid_step",
    summary="One SPH step over a freshly compacted, capacity-limited cell pair list.",
    reference=("sph_fluid_step",),
    kernel=("build", "BINDING", "emit", "bind", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
