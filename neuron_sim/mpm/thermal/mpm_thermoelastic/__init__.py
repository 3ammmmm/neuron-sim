"""Isotropic thermal expansion with StVK elasticity per original reference volume."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_thermoelastic",
    summary="Isotropic thermal expansion with StVK elasticity per original reference volume.",
    reference=("ThermoelasticResult", "mpm_thermoelastic"),
    kernel=("build", "BINDING", "ParticleData", "ThermoelasticResult", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
