"""Implicit PD with a read-only generalized load for this frame's prediction."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="implicit_pd_loaded_step",
    summary="Implicit PD that predicts free velocity with this frame's external load, then submits drives only.",
    reference=("run",),
    kernel=("build", "emit"),
    static=("STAGES", "HISTORY", "BINDING", "fields"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
