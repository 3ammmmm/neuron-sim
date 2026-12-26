"""Nearest visible geometry hit, distance and geom id, for batched world-space rays."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="ray",
    summary="Nearest visible geometry hit, distance and geom id, for batched world-space rays.",
    reference=("ray_geom", "ray", "run"),
    kernel=("build", "emit", "build_resident", "sbuf_bytes"),
    static=("BINDING", "groups"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
