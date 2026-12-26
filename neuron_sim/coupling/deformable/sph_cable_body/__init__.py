"""One SPH, axial cable and rigid anchor step with static incidence."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_cable_body",
    summary="Advance SPH particles, axial cable nodes and anchored rigid bodies together in one step.",
    reference=("CableBodyStep", "run"),
    kernel=("build", "BINDING", "CableBodyStep", "FreeMotionResult", "emit", "pack", "unpack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
