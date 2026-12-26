"""Distributed compliant seams between swelling cloth and oriented cables."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="wet_cloth_cable",
    summary="Evaluate wet membrane forces and two-sided seam forces between cloth edges and cable links.",
    reference=("WetClothCable", "wet_cloth_cable"),
    kernel=("build", "WetClothCable", "emit", "wet_cloth_cable"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="wet_cloth_cable",
    status="simulator",
    internal=False,
)
