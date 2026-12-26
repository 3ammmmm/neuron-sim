"""Candidate contacts of the seven ellipsoid and cylinder pair families present in the layout."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_sdf",
    summary="Candidate contacts of the seven ellipsoid and cylinder pair families present in the layout.",
    reference=("capsule_cylinder", "cylinder_cylinder", "run"),
    kernel=(),
    static=("STAGES", "CAND", "binding", "BINDING"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
