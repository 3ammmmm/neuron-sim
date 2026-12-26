"""Bounded material volume history and simultaneous tetrahedral XPBD projections."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_volume_relaxation",
    summary="Relaxing tetrahedral material volume history followed by synchronous XPBD volume projections.",
    reference=("VolumeRelaxationStep", "pbd_volume_relaxation"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
