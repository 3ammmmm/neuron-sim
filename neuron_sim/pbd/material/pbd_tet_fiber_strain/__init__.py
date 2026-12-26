"""Batched tetrahedral fiber strain constraints."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_tet_fiber_strain",
    summary="Compliant limits on the stretch of material fibers embedded in tetrahedra.",
    reference=("FiberStrainStep", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
