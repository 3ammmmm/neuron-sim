"""Per-axis observation history for coupled implicit PD."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_observation_gap",
    summary="Observation history and force-limited coupled implicit PD in one launch.",
    reference=("ObservationState", "GapResult", "step"),
    kernel=("build", "ObservationState", "GapResult", "BINDING", "emit", "bind", "unpack", "step"),
    static=(),
    host=(),
    device_entry="step",
    reference_entry="step",
    status="simulator",
    internal=False,
)
