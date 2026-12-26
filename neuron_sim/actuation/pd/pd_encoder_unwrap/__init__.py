"""Batched modulo encoders feeding coupled implicit PD."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_encoder_unwrap",
    summary="Unwrap batched modulo encoder counts into joint position and velocity that feed coupled implicit PD.",
    reference=("EncoderState", "EncoderResult", "step"),
    kernel=("build", "EncoderState", "EncoderResult", "BINDING", "emit", "bind", "unpack", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
