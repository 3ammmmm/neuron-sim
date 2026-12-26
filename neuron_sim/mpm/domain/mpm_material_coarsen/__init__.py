"""Fixed-slot, material-local MPM coarsening on a trilinear grid."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_material_coarsen",
    summary="Atomic reduction of each requested cell and material group to a given number of survivors.",
    reference=("OK", "EMPTY", "BAD_REQUEST", "DUPLICATE", "BAD_SOURCE", "HISTORY_CONFLICT", "Result",
               "mpm_material_coarsen"),
    kernel=("build", "PARTICLE", "RECORD", "EXTRA", "BINDING", "Data", "Result", "Spec", "emit", "prepare",
            "unpack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
