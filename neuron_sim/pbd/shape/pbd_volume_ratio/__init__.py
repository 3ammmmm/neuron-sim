"""Compliant constraints on pairs of signed tetrahedral region volumes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_volume_ratio",
    summary="Ordered XPBD projection of target ratios between pairs of signed tetrahedral region volumes.",
    reference=("VolumeRatioStep", "pbd_volume_ratio"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
