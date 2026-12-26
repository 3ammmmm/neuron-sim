"""Quadratic PIC, ordered cloth face exchange and moving-body attachment in one step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_cloth_body",
    summary="One quadratic PIC, deforming cloth and moving-body attachment substep.",
    reference=("MpmClothBody", "run"),
    kernel=("build", "Exchange", "Attachment", "Cloth", "Rigid", "Result", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
