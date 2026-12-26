"""Transfer a runtime contact patch by fixed cyclic cone projections."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_patch_transfer",
    summary="Whole-patch PGS history transfer by cyclic friction-cone projections.",
    reference=("pgs_patch_transfer",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
