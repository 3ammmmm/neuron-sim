"""Conservative SPH mass-fraction diffusion followed by solutal buoyancy."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_solutal_buoyancy",
    summary="SPH mass-fraction diffusion with shared budgets followed by a solutal Boussinesq particle update.",
    reference=("sph_solutal_buoyancy",),
    kernel=("build", "BINDING", "emit", "prepare", "sph_solutal_buoyancy"),
    static=(),
    host=(),
    device_entry="sph_solutal_buoyancy",
    status="simulator",
    internal=False,
)
