"""Independent PBD distance projections on particle pairs, without accumulation."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_distance",
    summary="Independent projection of each particle pair toward its rest length, with a solvability flag.",
    reference=("pbd_distance",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
