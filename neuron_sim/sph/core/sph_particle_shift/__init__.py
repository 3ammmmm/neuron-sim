"""SPH particle redistribution with first-order field transport."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_particle_shift",
    summary="SPH particle shifting down the concentration gradient with first-order transport of velocity and density.",
    reference=("sph_particle_shift",),
    kernel=("build", "BINDING", "emit", "sph_particle_shift"),
    static=(),
    host=(),
    device_entry="sph_particle_shift",
    status="simulator",
    internal=False,
)
