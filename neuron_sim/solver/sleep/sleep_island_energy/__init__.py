"""Kinetic activity of already assembled rigid-body sleep islands."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sleep_island_energy",
    summary="Kinetic energy per body and island with sleep eligibility for the current island labels.",
    reference=("SleepEnergy", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
