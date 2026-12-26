"""Surface witnesses for an exterior sphere center on an overlapping ellipsoid principal axis."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sphere_ellipsoid_axis_witness",
    summary="Sphere and ellipsoid surface witnesses for a sphere center on an ellipsoid principal axis.",
    reference=("sphere_ellipsoid_axis_witness",),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)
