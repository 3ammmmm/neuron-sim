"""Dissipative interphase drag with FLIP and thermal feedback on a shared MPM grid."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_interface_dissipation",
    summary="Interphase drag between MPM phases with heat release and particle velocity and temperature feedback.",
    reference=("InterfaceDissipation", "mpm_interface_dissipation"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
