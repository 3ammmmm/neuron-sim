"""Conservative local SPH refinement and coarsening on fixed slots."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_split_merge",
    summary="Split and merge SPH particles on fixed slots, conserving mass and mass moments.",
    reference=("DISABLED", "APPLIED", "INVALID", "MATERIAL_MISMATCH", "CONFLICT", "NO_SPACE", "sph_split_merge"),
    kernel=("build", "STATE", "BINDING", "IDS", "BITS", "BASE", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
