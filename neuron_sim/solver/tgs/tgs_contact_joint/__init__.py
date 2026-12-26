"""Fixed-budget TGS contact and joint sweeps on a shared body table."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_contact_joint",
    summary="Sweep TGS joints and contacts on a shared body table and record substep histories.",
    reference=("ContactJointTrace", "tgs_contact_joint"),
    kernel=("build", "ContactJointTrace", "BINDING", "emit", "pack", "unpack", "tgs_contact_joint"),
    static=(),
    host=(),
    device_entry="tgs_contact_joint",
    status="chip",
    internal=False,
)
