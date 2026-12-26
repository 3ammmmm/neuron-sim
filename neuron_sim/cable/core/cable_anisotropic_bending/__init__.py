"""Two-axis elastic bending of directed cable chains, with static node reduction."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_anisotropic_bending",
    summary="Two-axis bending curvatures, energies, hinge forces and node loads on directed cable chains.",
    reference=("CableAnisotropicBending", "assemble"),
    kernel=("build", "CableAnisotropicBending", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
    reference_entry="assemble",
)
