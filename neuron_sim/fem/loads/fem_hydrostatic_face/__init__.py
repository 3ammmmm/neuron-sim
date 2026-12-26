"""Hydrostatic loads on oriented current FEM boundary triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_hydrostatic_face",
    summary="Hydrostatic pressure loads, wet area and pressure centers on oriented FEM boundary triangles.",
    reference=("FemHydrostaticFace", "fem_hydrostatic_face"),
    kernel=("build", "FemHydrostaticFace", "BINDING", "emit", "HydroKernel", "fem_hydrostatic_face"),
    static=(),
    host=(),
    device_entry="fem_hydrostatic_face",
    status="simulator",
    internal=False,
)
