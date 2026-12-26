"""Tension-only plastic flow in the warp and weft of cloth triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_plastic_metric",
    summary="Tension-only warp and weft plastic rest metric update with elastic membrane forces.",
    reference=("ClothPlasticMetric", "cloth_plastic_metric"),
    kernel=("build", "ClothPlasticMetric", "BINDING", "emit", "cloth_plastic_metric"),
    static=(),
    host=(),
    device_entry="cloth_plastic_metric",
    status="simulator",
    internal=False,
)
