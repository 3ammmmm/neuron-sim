"""One SPH surface exchange followed by compliant cloth-to-cable links."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_cloth_cable_step",
    summary="One SPH surface exchange followed by compliant cloth-to-cable links.",
    reference=("sph_cloth_cable_step",),
    kernel=("build", "BINDING", "Topology", "emit", "prepare", "run", "sph_cloth_cable_step"),
    static=(),
    host=(),
    device_entry="sph_cloth_cable_step",
    status="simulator",
    internal=False,
)
