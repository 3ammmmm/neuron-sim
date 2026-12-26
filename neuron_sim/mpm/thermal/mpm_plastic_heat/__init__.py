"""Small-strain plastic work and conservative MPM heat transfer."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_plastic_heat",
    summary="Plastic dissipation heat with capacity-weighted conservative transfer over the MPM grid.",
    reference=("PlasticHeat", "run"),
    kernel=("build", "BINDING", "PlasticHeat", "execute_ops", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
