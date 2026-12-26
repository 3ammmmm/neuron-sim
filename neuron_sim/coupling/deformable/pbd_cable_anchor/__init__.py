"""Ordered XPBD projection of particles onto material points of a cable."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_cable_anchor",
    summary="Ordered XPBD projection of particles onto material points of a cable.",
    reference=("Side", "History", "AnchorStep", "run"),
    kernel=("build", "Side", "History", "AnchorStep", "emit", "prepare", "execute", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
