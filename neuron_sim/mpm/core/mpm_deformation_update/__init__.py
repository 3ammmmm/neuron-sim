"""Explicit MPM deformation update from spatial shape-function gradients."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_deformation_update",
    summary="Environment-local MPM velocity gradients and explicit deformation update.",
    reference=("mpm_deformation_update",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
