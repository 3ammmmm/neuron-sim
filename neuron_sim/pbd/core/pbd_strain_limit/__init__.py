"""Batched PBD step with unilateral compression and stretch limits."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_strain_limit",
    summary="One PBD step of prediction, Jacobi projections of edge lengths into compression and stretch limits, and velocity recovery.",
    reference=("StrainLimitStep", "pbd_strain_limit"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
