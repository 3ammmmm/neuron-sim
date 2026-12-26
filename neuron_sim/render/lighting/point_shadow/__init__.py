"""Point-light cube depth lookup and seamless four-tap shadow comparison."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="point_shadow",
    summary="Point-light cube depth lookup and seamless four-tap shadow comparison.",
    reference=("PointShadow", "point_shadow"),
    kernel=("build", "PointShadow", "ShadowSpec", "BINDING", "bind", "emit", "point_shadow"),
    static=(),
    host=(),
    device_entry="point_shadow",
    status="simulator",
    internal=False,
)
