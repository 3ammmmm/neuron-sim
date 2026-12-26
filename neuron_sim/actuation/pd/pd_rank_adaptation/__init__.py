"""Rank-adaptive implicit PD for stacked scalar tasks."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_rank_adaptation",
    summary="Rank-adaptive implicit PD on independent, fixed-size task stacks.",
    reference=("RankResult", "step"),
    kernel=("build", "BINDING", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    reference_entry="step",
    status="simulator",
    internal=False,
)
