"""Batched recursive Newton–Euler forces in the COM frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="rne",
    summary="Recursive Newton-Euler bias forces in the centre-of-mass frame.",
    reference=("rne", "run"),
    kernel=("build", "emit_cacc", "emit_cfrc", "emit", "sbuf_bytes"),
    static=("BINDING",),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
