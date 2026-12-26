"""Environment-atomic material-point refinement with local slot allocation."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_particle_refine",
    summary="Environment-atomic MPM particle refinement into unused particle slots.",
    reference=("Result", "mpm_particle_refine"),
    kernel=("build", "FIELDS", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
