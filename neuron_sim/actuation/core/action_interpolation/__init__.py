"""Batched control transitions between a held anchor and a timed target."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="action_interpolation",
    summary="Batched float32 control transitions with device-resident history selection.",
    reference=("BEFORE", "ACTIVE", "DONE", "InterpolationHistory", "InterpolationResult", "interpolate"),
    kernel=("build", "InterpolationHistory", "InterpolationResult", "BINDING", "emit", "bind", "result",
            "interpolate"),
    static=(),
    host=(),
    device_entry="interpolate",
    status="simulator",
    internal=False,
    reference_entry="interpolate",
)
