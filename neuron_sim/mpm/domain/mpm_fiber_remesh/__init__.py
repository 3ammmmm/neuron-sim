"""Fiber-aware refinement or coarsening of MPM particles with their fiber groups."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_fiber_remesh",
    summary="Fiber-aware particle split or merge followed by the fiber constitutive response.",
    reference=("Result", "mpm_fiber_remesh"),
    kernel=("build", "Data", "emit"),
    static=("STAGES", "MISSING_GROUP", "MATERIAL_CONFLICT", "BASE", "GROUP", "STATE", "BINDING"),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
