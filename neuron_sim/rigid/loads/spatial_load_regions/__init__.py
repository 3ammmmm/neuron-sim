"""Instantaneous loads from moving, oriented boxes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="spatial_load_regions",
    summary="Loads from moving oriented boxes with cubic fades, summed into world wrenches on sample bodies.",
    reference=("SpatialLoads", "spatial_load_regions"),
    kernel=("build", "BINDING", "SpatialLoads", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
