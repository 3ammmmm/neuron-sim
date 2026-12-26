"""Independent signed tetrahedral volume projections without accumulation."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_volume",
    summary="Independent projection of each tetrahedron toward its signed rest volume.",
    reference=("pbd_volume",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
