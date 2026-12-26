"""Unilateral XPBD projection for polylines sharing one slack budget."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_slack_pool",
    summary="Weighted slack allocation from one budget and unilateral projection of the unmet polyline stretch.",
    reference=("SlackPoolStep", "pbd_slack_pool"),
    kernel=("build", "SlackPoolStep", "BINDING", "emit", "pbd_slack_pool"),
    static=(),
    host=(),
    device_entry="pbd_slack_pool",
    status="simulator",
    internal=False,
)
