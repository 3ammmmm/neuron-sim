"""Regional stress-free surface growth and coupled area/stretch projection."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_surface_growth",
    summary="Regional growth of triangle material charts followed by coupled area and stretch projections.",
    reference=("SurfaceGrowthStep", "pbd_surface_growth"),
    kernel=("build", "BINDING", "GrowthModel", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
