"""Zero-margin native convex contact of one ordered ellipsoid and cylinder pair."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="ellipsoid_cylinder_pair",
    summary="Zero-margin native convex contact of one ordered ellipsoid and cylinder pair.",
    reference=("ellipsoid_cylinder_pair",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
