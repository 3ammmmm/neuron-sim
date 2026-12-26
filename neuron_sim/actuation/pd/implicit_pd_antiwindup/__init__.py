"""Coupled end-state PD with a bounded integral force bias."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="implicit_pd_antiwindup",
    summary="Coupled implicit PD with force limits and a bounded anti-windup integral bias.",
    reference=("Result", "run"),
    kernel=("build", "BINDING", "emit", "bind"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
