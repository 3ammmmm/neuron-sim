"""Conservative moisture transfer between cloth faces and lumped wet loads."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_moisture_mass",
    summary="One explicit moisture exchange step between cloth faces with lumped wet nodal mass and gravity load.",
    reference=("ClothMoistureMass", "run"),
    kernel=("build", "ClothMoistureMass", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
