"""Batched heat exchange between SPH particles and moving PBD nodes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_pbd_heat",
    summary="Exchange heat between SPH particles and PBD nodes inside the smoothing radius with a capped load.",
    reference=("sph_pbd_heat",),
    kernel=("build", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
