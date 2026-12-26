"""Nearest eligible instance, primitive and world position at queried pixels of layered camera images."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_pick",
    summary="Nearest eligible instance, primitive and world position at queried pixels of layered camera images.",
    reference=("RenderPick", "render_pick"),
    kernel=("build", "BINDING", "PickSpec", "RenderPick", "bind", "emit", "render_pick"),
    static=(),
    host=(),
    device_entry="render_pick",
    status="simulator",
    internal=False,
)
