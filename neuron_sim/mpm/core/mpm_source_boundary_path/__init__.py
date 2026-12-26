"""Moving heat sources, conduction and fixed-temperature nodes on a frozen MPM stencil."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_source_boundary_path",
    summary="Moving heat sources, grid conduction and fixed-temperature nodes over one thermal MPM frame.",
    reference=("SourceBoundaryPath", "run"),
    kernel=("build", "SourceBoundaryPath", "Model", "emit", "prepare", "run"),
    static=("STAGES", "MIDPOINTS", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
