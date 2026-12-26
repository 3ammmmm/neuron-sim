"""One-shot tensile energy release on a distance frame's slot layout."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_release_energy",
    summary="Ordered one-shot settlement of stored tensile energy when distance links are released.",
    reference=("ReleaseEnergy", "pbd_release_energy"),
    kernel=("build", "BINDING", "ReleaseEnergy", "emit", "pbd_release_energy"),
    static=(),
    host=(),
    device_entry="pbd_release_energy",
    status="simulator",
    internal=False,
)
