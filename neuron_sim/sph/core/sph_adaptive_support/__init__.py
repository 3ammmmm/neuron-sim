"""Fixed-round adaptive Poly6 smoothing lengths, density and omega for SPH particles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_adaptive_support",
    summary="Fixed-round adaptive Poly6 smoothing lengths with density, omega and neighbor masks.",
    reference=("sph_adaptive_support",),
    kernel=("build", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
