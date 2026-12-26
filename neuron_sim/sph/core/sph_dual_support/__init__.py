"""Dual-support Poly6 SPH pressure step with per-particle smoothing lengths."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_dual_support",
    summary="One semi-implicit SPH step: Poly6 support from each particle's own length, pair pressure forces, then integration.",
    reference=("sph_dual_support",),
    kernel=("build", "BINDING", "emit", "pack", "sph_dual_support", "run"),
    static=(),
    host=(),
    device_entry="sph_dual_support",
    status="simulator",
    internal=False,
)
