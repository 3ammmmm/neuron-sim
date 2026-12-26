"""Two-sided cloth evaporation with lumped water and sensible heat budgets."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_evaporation",
    summary="Two-sided evaporation from cloth faces with nodal water rationing and latent cooling.",
    reference=("ClothEvaporation", "cloth_evaporation"),
    kernel=("build", "ClothEvaporation", "BINDING", "emit", "cloth_evaporation"),
    static=(),
    host=(),
    device_entry="cloth_evaporation",
    status="simulator",
    internal=False,
)
