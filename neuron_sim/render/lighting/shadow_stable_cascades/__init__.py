"""World-anchored, rotation-stable directional shadow cascades."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="shadow_stable_cascades",
    summary="World-anchored, rotation-stable directional shadow cascades.",
    reference=("StableCascades", "run"),
    kernel=("build", "BINDING", "StableCascades", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
