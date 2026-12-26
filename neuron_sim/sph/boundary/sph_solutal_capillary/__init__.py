"""Explicit SPH interface transport and thermal/solutal capillary forces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_solutal_capillary",
    summary="Reconstruct SPH interfaces, apply thermal and solutal capillary stress and limited mass transfer.",
    reference=("sph_solutal_capillary",),
    kernel=("build", "BINDING", "emit", "sph_solutal_capillary"),
    static=(),
    host=(),
    device_entry="sph_solutal_capillary",
    status="simulator",
    internal=False,
)
