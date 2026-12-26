"""Direct lighting of surface points from one-sided rectangular emitters by fixed sample patterns."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="area_lighting",
    summary="Direct lighting of surface points from one-sided rectangular emitters by fixed sample patterns.",
    reference=("AreaLighting", "area_lighting"),
    kernel=("build", "BINDING", "AreaLighting", "bind", "emit", "area_lighting"),
    static=(),
    host=(),
    device_entry="area_lighting",
    status="simulator",
    internal=False,
)
