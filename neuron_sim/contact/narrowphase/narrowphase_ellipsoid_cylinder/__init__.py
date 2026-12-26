"""Candidate contacts of zero-margin ellipsoid and cylinder pairs, one slot per pair."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_ellipsoid_cylinder",
    summary="Candidate contacts of zero-margin ellipsoid and cylinder pairs, one slot per pair.",
    reference=("candidates", "run"),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("STAGES", "BINDING", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
