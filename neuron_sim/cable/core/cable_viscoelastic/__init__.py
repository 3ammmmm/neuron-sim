"""Tension-only standard linear solid on directed cable segments, with relaxation history."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_viscoelastic",
    summary="Tension-only standard linear solid on directed cable segments, with relaxation history.",
    reference=("CableViscoelastic", "run"),
    kernel=("build", "CableViscoelastic", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
