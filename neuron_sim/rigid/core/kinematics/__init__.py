"""Forward kinematics: world poses of bodies, joints, geoms and sites from joint positions."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="kinematics",
    summary="Forward kinematics of bodies, inertial frames, joint anchors and axes, geoms and sites.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("BINDING", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
