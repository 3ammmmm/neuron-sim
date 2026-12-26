"""Enthalpy-driven solid and liquid MPM stresses with particle-to-node force transfer."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_phase_stress",
    summary="Enthalpy-driven solid and liquid Cauchy stresses and node-owned MPM force transfer.",
    reference=("PhaseStress", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
