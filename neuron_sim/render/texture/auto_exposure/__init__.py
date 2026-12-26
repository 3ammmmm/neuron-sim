"""Per-camera histogram metering and temporal exposure adaptation in linear light."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="auto_exposure",
    summary="Per-view survival counts, trimmed log metering and temporal exposure adaptation.",
    reference=("AutoExposure", "adapt"),
    kernel=("build", "BINDING", "Spec", "AutoExposure", "bind", "emit", "adapt"),
    static=(),
    host=(),
    device_entry="adapt",
    status="simulator",
    internal=False,
    reference_entry="adapt",
)
