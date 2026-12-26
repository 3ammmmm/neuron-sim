"""Resident bilateral block PGS with per-lane endpoint routing."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_joint_block",
    summary="Fixed-round bilateral joint block PGS in shared rigid-body velocity space.",
    reference=("JointBlockResult", "pgs_joint_block"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
