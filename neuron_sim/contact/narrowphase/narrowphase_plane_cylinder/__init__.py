"""Plane–cylinder contact candidates, up to four per pair, in MuJoCo generation order."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_plane_cylinder",
    summary="Plane-cylinder contact candidates, up to four per pair, in MuJoCo generation order.",
    reference=("candidates", "run"),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("BINDING", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
