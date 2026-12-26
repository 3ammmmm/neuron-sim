"""Minimum-image Poly6 pressure step for SPH particles in an orthogonal periodic box."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_periodic_step",
    summary="Wrap SPH particles into a periodic box, evaluate Poly6 pressure forces and advance them.",
    reference=("sph_periodic_step",),
    kernel=("build", "BINDING", "execute_ops", "emit", "pack", "execute", "sph_periodic_step"),
    static=(),
    host=(),
    device_entry="sph_periodic_step",
    status="simulator",
    internal=False,
)
