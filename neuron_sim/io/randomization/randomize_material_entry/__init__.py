"""Committed randomized geometry materials mixed into the active contact candidates."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="randomize_material_entry",
    summary="Install committed geometry material tables, then mix the active implicit contacts.",
    reference=("run",),
    kernel=("build",),
    static=("STAGES", "OUTPUTS", "BINDING", "topology"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
