"""Ellipsoid pair contact candidates, one slot per pair, for standalone queries and contact assembly."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="narrowphase_ellipsoid_ellipsoid",
    summary="Ellipsoid pair contact candidates, one slot per pair, for standalone queries and contact assembly.",
    reference=("candidates", "run"),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("BINDING",),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
