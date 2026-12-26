"""MPM particle advection after grid-to-particle velocity recovery."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_particle_advection",
    summary="Advance MPM positions using this frame's recovered particle velocities.",
    reference=("mpm_particle_advection",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
