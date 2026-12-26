"""Current-frame contact material commit, run as its own step segment."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="material_response_step",
    summary="Commit current-frame contact material values without rewriting contact records.",
    reference=("run", "apply_response", "assemble"),
    kernel=("build", "BINDING"),
    static=("STAGES", "BINDING", "RESPONSE", "MaterialResponse", "extension", "rule", "destinations"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
