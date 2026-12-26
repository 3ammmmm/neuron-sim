"""Cohesionless Drucker-Prager return with a tension cutoff and node-owned MPM forces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_frictional_yield",
    summary="Cohesionless Drucker-Prager return with a tension cutoff and node-owned MPM force reduction.",
    reference=("FrictionalYieldResult", "mpm_frictional_yield"),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
