"""Persistent energy tanks for implicit transmission PD."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_energy_tank",
    summary="Implicit transmission feedback with persistent, independently resettable per-group energy tanks.",
    reference=("TankResult", "step"),
    kernel=("build", "BINDING", "TankResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
