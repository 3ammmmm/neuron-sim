"""Depth measurements with dropout, noise, clipping and quantization from caller-supplied samples."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="depth_measurement_randomization",
    summary="Measure batched depth frames with dropout, range-dependent noise, clipping and quantization.",
    reference=("DepthMeasurement", "depth_measurement_randomization"),
    kernel=("build", "DepthMeasurement", "BINDING", "emit", "depth_measurement_randomization"),
    static=(),
    host=(),
    device_entry="depth_measurement_randomization",
    status="simulator",
    internal=False,
)
