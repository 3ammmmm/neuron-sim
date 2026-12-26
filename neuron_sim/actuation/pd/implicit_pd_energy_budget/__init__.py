"""One-step energy allocation for coupled implicit transmission PD."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="implicit_pd_energy_budget",
    summary="Coupled implicit transmission PD with group energy allocation, debit and regeneration.",
    reference=("EnergyResult", "step"),
    kernel=("build", "BINDING", "EnergyResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
