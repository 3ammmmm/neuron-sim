"""Commit the selected Newton endpoint and its row forces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="newton_commit_point",
    summary="Commit the selected Newton step endpoint and rebuild its row forces.",
    reference=("CommitPoint", "newton_commit_point"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
