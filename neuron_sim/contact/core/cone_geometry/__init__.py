"""Analytic cone geometry declared on box carriers."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cone_geometry",
    summary="Analytic cones attached to box carriers and the cone pair table of a model.",
    reference=(),
    kernel=(),
    static=("BINDING", "Cone", "Pair", "dispatch"),
    host=("declared_pairs", "put_model", "attach"),
    device_entry=None,
    status="chip",
    internal=False,
)
