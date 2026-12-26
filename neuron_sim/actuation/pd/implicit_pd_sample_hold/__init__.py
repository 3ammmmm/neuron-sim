"""Multi-rate sample-and-hold feedback for a frozen transmission."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="implicit_pd_sample_hold",
    summary="Multi-rate implicit PD that holds delayed target and feedback samples on integer tick clocks.",
    reference=("Samples", "State", "Result", "step"),
    kernel=("build", "BINDING", "Samples", "State", "Result", "emit", "bind", "result", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
