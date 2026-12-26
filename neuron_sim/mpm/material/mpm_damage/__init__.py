"""Irreversible tensile damage for StVK MPM particles with node-owned internal forces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_damage",
    summary="Irreversible tensile damage for StVK MPM particles and node-owned internal force reduction.",
    reference=("DamageResult", "mpm_damage"),
    kernel=("build", "BINDING", "DamageResult", "emit", "bind", "unpack", "mpm_damage"),
    static=(),
    host=(),
    device_entry="mpm_damage",
    status="simulator",
    internal=False,
)
