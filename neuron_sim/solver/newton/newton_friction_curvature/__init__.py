"""Newton matrix contribution of one friction-loss row per environment."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="newton_friction_curvature",
    summary="Cost Hessian of one quadratic friction-loss row per environment.",
    reference=("friction_curvature",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
