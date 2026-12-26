"""Two-range current sensing with PI winding control."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="current_feedback_range",
    summary="Two-range current sensing and PI winding control with committed sample history.",
    reference=("CurrentFeedbackResult", "run"),
    kernel=("build", "CurrentFeedbackResult", "BINDING", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
