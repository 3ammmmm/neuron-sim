"""Resident frictionless patch PGS on standalone, dynamic contact ports."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_normal_patch",
    summary="Fixed-budget block PGS for frictionless contact patches.",
    reference=("pgs_normal_patch",),
    kernel=("build", "BINDING", "EPS", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
