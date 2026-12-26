"""Material-local face conduction and implicit contact heat on an MPM grid."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_contact_heat_network",
    summary="Material-local face conduction and implicit contact heat on an MPM grid.",
    reference=("ContactHeat", "run"),
    kernel=("build", "ContactHeat", "BINDING", "Spec", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
