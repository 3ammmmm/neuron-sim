"""Tension-only surface fibers sampled in triangular material charts."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_surface_fiber",
    summary="Tension-only compliant fibers that limit stretch along a material direction on each triangle.",
    reference=("SurfaceFiberStep", "pbd_surface_fiber"),
    kernel=("build", "BINDING", "FiberModel", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
