"""Linear material lighting with texture, ambient, diffuse and Blinn highlights under per-light shadows."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="material_lighting",
    summary="Linear material lighting with texture, ambient, diffuse and Blinn highlights under per-light shadows.",
    reference=("material_lighting",),
    kernel=("build", "BINDING", "bind", "emit", "material_lighting"),
    static=(),
    host=(),
    device_entry="material_lighting",
    status="chip",
    internal=False,
)
