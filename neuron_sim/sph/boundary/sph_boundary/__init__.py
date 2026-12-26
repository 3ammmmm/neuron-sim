"""Moving SPH boundary samples and per-wall reactions in world coordinates."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_boundary",
    summary="Density, pressure and viscous loads between SPH fluid and moving boundary samples, with per-wall reactions.",
    reference=("sph_boundary",),
    kernel=("build", "BINDING", "emit", "bind", "run", "sph_boundary"),
    static=(),
    host=(),
    device_entry="sph_boundary",
    status="chip",
    internal=False,
)
