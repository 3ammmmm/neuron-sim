"""Ordered projection between predicted PBD nodes and rigid bodies with one final velocity handoff."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_rigid_exchange",
    summary="Ordered projection between predicted PBD nodes and rigid bodies with one final velocity handoff.",
    reference=("run",),
    kernel=("build", "emit", "run", "pbd_rigid_exchange"),
    static=("STAGES", "History", "Exchange", "BINDING", "Spec", "bind"),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
