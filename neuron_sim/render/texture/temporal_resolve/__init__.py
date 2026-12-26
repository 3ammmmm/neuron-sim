"""Reprojection and resolve of linear RGB history in independent batched camera views."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="temporal_resolve",
    summary="Reprojects previous camera frames and blends accepted history into linear RGB.",
    reference=("TemporalFrame", "TemporalResolve", "temporal_resolve"),
    kernel=("build", "BINDING", "TemporalFrame", "TemporalResolve", "FrameSpec", "ResolveKernel", "emit",
            "temporal_resolve"),
    static=(),
    host=(),
    device_entry="temporal_resolve",
    status="simulator",
    internal=False,
)
