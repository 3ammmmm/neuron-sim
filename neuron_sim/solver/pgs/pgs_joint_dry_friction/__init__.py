"""Fixed-order dry friction on standalone velocity and constraint ports."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pgs_joint_dry_friction",
    summary="Fixed-sweep dry friction on a shared generalized velocity.",
    reference=("FrictionResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
