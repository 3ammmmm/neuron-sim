"""Dual-encoder observation and implicit load feedback for series-elastic pairs."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="dual_encoder_elastic",
    summary="Dual-encoder observation with predicted load feedback driving an implicit series-elastic step.",
    reference=("EncoderState", "Observation", "FeedbackResult", "observe", "step"),
    kernel=("build", "BINDING", "emit", "bind"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    reference_entry="step",
    prepare="bind",
    build_arguments=(("nu", "qvel.shape[1]"),),
)
