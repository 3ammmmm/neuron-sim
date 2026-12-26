"""Finite-rate friction clutches between independent pairs of shafts."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_clutch_sync",
    summary="Finite-rate friction clutches between independent pairs of rotor and load shafts.",
    reference=("ClutchSyncResult", "run"),
    kernel=("build", "BINDING", "ClutchSyncResult", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
