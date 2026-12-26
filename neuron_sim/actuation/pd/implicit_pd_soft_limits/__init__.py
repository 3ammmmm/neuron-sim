"""Batched implicit drives and unilateral joint stops."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="implicit_pd_soft_limits",
    summary="Fixed-round coupled implicit drives with unilateral spring-damper joint stops.",
    reference=("SoftLimitResult", "solve"),
    kernel=("build", "BINDING", "SoftLimitResult", "emit", "bind", "solve"),
    static=(),
    host=(),
    device_entry="solve",
    status="simulator",
    internal=False,
    reference_entry="solve",
)
