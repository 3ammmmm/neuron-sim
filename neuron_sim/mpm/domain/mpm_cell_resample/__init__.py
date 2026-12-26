"""Conservative, fixed-slot MPM cell resampling."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_cell_resample",
    summary="Atomic replacement of each requested cell and material group of MPM particles.",
    reference=("Particles", "Result", "mpm_cell_resample"),
    kernel=("build", "PARTICLE", "BINDING", "Data", "Spec", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
)
