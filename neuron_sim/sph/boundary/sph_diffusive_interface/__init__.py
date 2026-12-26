"""Synchronous SPH mass diffusion followed by a diffuse-interface capillary impulse."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_diffusive_interface",
    summary="Diffuse one species between SPH particles, then apply a diffuse-interface capillary impulse.",
    reference=("sph_diffusive_interface",),
    kernel=("build", "emit", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
