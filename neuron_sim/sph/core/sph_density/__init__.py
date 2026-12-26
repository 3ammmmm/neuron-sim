"""Three-dimensional SPH neighborhoods and mass density, rebuilt each frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_density",
    summary="All-pairs SPH neighborhoods and Poly6 mass density, rebuilt each frame.",
    reference=("run",),
    kernel=("build", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
