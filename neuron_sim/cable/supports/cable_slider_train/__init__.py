"""Material-rank projection and nodal reaction on a frozen cable."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_slider_train",
    summary="Material-rank projection and nodal reaction on a frozen cable.",
    reference=("CableSliderTrain", "run"),
    kernel=("build", "CableSliderTrain", "emit", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
