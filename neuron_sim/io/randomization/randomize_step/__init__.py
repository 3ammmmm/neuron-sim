"""One addressed random block and an atomic material and inertia update per environment."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="randomize_step",
    summary="Sample one addressed block per environment and optionally install material and inertia overrides.",
    reference=("randomize_step", "run"),
    kernel=("build", "emit", "resident_leaf", "build_resident", "randomize_step"),
    static=("STAGES", "MATERIAL", "INERTIA", "SOURCE", "PARAMETERS", "HISTORY", "STATE", "BINDING",
            "parameter_shapes"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
