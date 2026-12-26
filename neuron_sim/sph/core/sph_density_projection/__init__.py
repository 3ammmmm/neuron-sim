"""Fixed-round SPH density projection on a frozen neighbor graph."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_density_projection",
    summary="Fixed-round half-relaxed Jacobi projection of SPH compression on a frozen neighbor graph.",
    reference=("sph_density_projection",),
    kernel=("build", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
