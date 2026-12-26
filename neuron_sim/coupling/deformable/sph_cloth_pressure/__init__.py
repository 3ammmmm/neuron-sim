"""Two-sided moving SPH boundary on the current cloth mesh."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_cloth_pressure",
    summary="Advance SPH particle and cloth node velocities across a moving triangular boundary for one step.",
    reference=("Result", "sph_cloth_pressure"),
    kernel=("build", "emit", "prepare", "unpack", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
