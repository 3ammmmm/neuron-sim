"""MPM return projection of particle velocities onto per-material kinetic energy budgets."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_return_energy_limit",
    summary="Limit internal kinetic energy per environment and material after MPM grid-to-particle transfer.",
    reference=("ReturnEnergyLimit", "mpm_return_energy_limit"),
    kernel=("build", "BINDING", "ReturnEnergyLimit", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
