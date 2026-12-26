"""Isothermal valve exchange between closed chambers with explicit pressure loading."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_chamber_valves",
    summary="Snapshot valve exchange and explicit pressure loading on closed shells.",
    reference=("ChamberValveStep", "pbd_chamber_valves"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
