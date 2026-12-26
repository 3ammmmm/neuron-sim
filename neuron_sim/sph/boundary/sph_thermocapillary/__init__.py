"""Two-phase SPH thermocapillary traction and particle step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_thermocapillary",
    summary="Reconstruct two-phase SPH normals and apply thermocapillary traction with a particle step.",
    reference=("sph_thermocapillary",),
    kernel=("build", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
