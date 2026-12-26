"""Temperature-dependent DC motor flux and winding current feedback."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="actuator_flux_feedback",
    summary="One winding current step of DC motors whose flux depends on temperature and irreversible demagnetization.",
    reference=("FluxFeedbackResult", "run"),
    kernel=("build", "BINDING", "FluxFeedbackResult", "bind", "run", "emit"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
