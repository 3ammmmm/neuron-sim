"""Soft cable stops with device-side endpoint selection and contact history."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_slider_stop",
    summary="Soft cable stops with device-side endpoint selection and contact history.",
    reference=("CableSliderStop", "run"),
    kernel=("build", "CableSliderStop", "emit", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
