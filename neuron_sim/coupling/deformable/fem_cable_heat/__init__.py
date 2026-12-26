"""Heat exchange between FEM tetrahedra or surface traces and a cable."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_cable_heat",
    summary="Resistive heat links between FEM tetrahedra and cable edges, and line exchange along surface traces.",
    reference=("SurfaceHeat", "FemCableHeat", "surface_heat", "run"),
    kernel=("build", "FemCableHeat", "BINDING", "emit", "prepare", "run", "SurfaceHeat", "emit_surface",
            "build_surface", "prepare_surface", "surface_heat", "unpack_surface"),
    static=("STAGES", "BINDING", "Quadrature", "bind"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
