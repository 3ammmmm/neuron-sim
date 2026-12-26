"""Mass-weighted material modes with box constraints and shared node projection."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_local_modes",
    summary="Bounded fits of material modes to particle clusters, blended into simultaneous compliant node updates.",
    reference=("LocalModesStep", "pbd_local_modes"),
    kernel=("build", "LocalModesStep", "BINDING", "emit", "pack", "unpack", "pbd_local_modes"),
    static=(),
    host=(),
    device_entry="pbd_local_modes",
    status="simulator",
    internal=False,
)
