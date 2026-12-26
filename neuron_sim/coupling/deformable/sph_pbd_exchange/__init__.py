"""Explicit exchange between SPH particles and barycentric PBD cloth samples."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_pbd_exchange",
    summary="Advance SPH particles against moving PBD triangle samples, then project compliant distance edges.",
    reference=("advance",),
    kernel=("build", "BINDING", "emit", "advance"),
    static=(),
    host=(),
    device_entry="advance",
    status="simulator",
    internal=False,
)
