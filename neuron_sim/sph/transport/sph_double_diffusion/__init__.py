"""Conservative SPH heat and solute transport with joint Boussinesq feedback."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_double_diffusion",
    summary="One SPH frame of conservative heat and solute transport with joint Boussinesq buoyancy.",
    reference=("sph_double_diffusion",),
    kernel=("build", "BINDING", "emit", "run", "sph_double_diffusion"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
