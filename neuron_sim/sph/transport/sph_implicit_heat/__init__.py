"""Conservative fixed-sweep backward Euler heat exchange on SPH neighbors."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_implicit_heat",
    summary="Fixed-sweep implicit SPH heat exchange with signed edge heat, reservoirs and a residual.",
    reference=("sph_implicit_heat",),
    kernel=("build", "BINDING", "emit", "sph_implicit_heat"),
    static=(),
    host=(),
    device_entry="sph_implicit_heat",
    status="simulator",
    internal=False,
)
