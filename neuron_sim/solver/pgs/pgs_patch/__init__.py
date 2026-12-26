"""Resident, fixed-round block PGS for shared friction patches."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_patch",
    summary="Fixed-round block PGS for shared friction patches.",
    reference=("pgs_patch",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
