"""Normal one-ring smoothing with independent signed-volume restoration."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_volume_smoothing",
    summary="Normal smoothing and signed-volume recovery on resident disjoint shells.",
    reference=("VolumeSmoothingStep", "pbd_volume_smoothing"),
    kernel=("build", "BINDING", "VolumeSmoothingStep", "Model", "emit", "prepare", "pbd_volume_smoothing"),
    static=(),
    host=(),
    device_entry="pbd_volume_smoothing",
    status="simulator",
    internal=False,
)
