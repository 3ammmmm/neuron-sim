"""Conservative water exchange between cloth faces with dry-basis orthotropic swelling."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_moisture_transport",
    summary="Conservative water exchange across shared cloth edges followed by moisture swelling loads.",
    reference=("ClothMoistureTransport", "cloth_moisture_transport"),
    kernel=("build", "ClothMoistureTransport", "emit", "cloth_moisture_transport"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="cloth_moisture_transport",
    status="simulator",
    internal=False,
)
