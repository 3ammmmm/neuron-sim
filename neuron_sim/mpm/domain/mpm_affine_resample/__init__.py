"""Fixed-slot APIC split and merge of MPM particles with grid reconstruction."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_affine_resample",
    summary="Fixed-slot APIC split and merge that preserves mass moments, then rebuilds the grid.",
    reference=("Result", "mpm_affine_resample"),
    kernel=("build", "PARTICLES", "REQUEST", "DIAGNOSTICS", "BINDING", "Data", "Result", "AXES", "Spec", "emit",
            "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
