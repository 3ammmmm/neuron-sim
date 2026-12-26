"""Sample asynchronous observation history rings at query times."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="observation_time_align",
    summary="Bracket each query time in an observation ring and interpolate, slerp or hold each channel.",
    reference=("TimeAlignResult", "observation_time_align"),
    kernel=("build", "BINDING", "AlignData", "Layout", "TimeAlignResult", "emit", "prepare",
            "observation_time_align", "run"),
    static=(),
    host=(),
    device_entry="observation_time_align",
    status="simulator",
    internal=False,
)
