"""Two-way SPH coupling to material points on a deforming triangle mesh."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_cloth_coupling",
    summary="Two-way SPH coupling to material points on a deforming triangle mesh.",
    reference=("sph_cloth_coupling",),
    kernel=("build", "BINDING", "Model", "State", "emit", "prepare", "sph_cloth_coupling"),
    static=(),
    host=(),
    device_entry="sph_cloth_coupling",
    status="simulator",
    internal=False,
)
