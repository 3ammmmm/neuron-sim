"""Volume-weighted Poly6 interpolation of SPH fields at moving points."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_multiscale_probe",
    summary="Multiscale Poly6 probes that return normalized field values, gradients and support.",
    reference=("run",),
    kernel=("build", "emit", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
