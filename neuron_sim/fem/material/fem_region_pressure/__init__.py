"""Regional volume penalty for linear tetrahedra."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_region_pressure",
    summary="Regional volume penalty for linear tetrahedra.",
    reference=("FemRegionPressure", "assemble"),
    kernel=("build", "FemRegionPressure", "BINDING", "emit", "RegionKernel", "assemble"),
    static=(),
    host=(),
    device_entry="assemble",
    status="simulator",
    internal=False,
    reference_entry="assemble",
)
