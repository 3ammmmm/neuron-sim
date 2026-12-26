"""SPH wall ghost states and the forces between fluid particles and moving walls."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_ghost_wall",
    summary="Extrapolate SPH ghost states at wall samples and compute fluid forces, wall reaction and torque.",
    reference=("sph_ghost_wall",),
    kernel=("build", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
