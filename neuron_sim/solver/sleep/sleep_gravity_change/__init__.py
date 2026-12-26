"""Prepare sleeping rigid bodies for a change in world gravity."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sleep_gravity_change",
    summary="Compare gravity loads before solving and wake the islands whose applied load changed.",
    reference=("GravityChange", "run"),
    kernel=("build", "BINDING", "Spec", "GravityChange", "bind", "run", "emit"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
