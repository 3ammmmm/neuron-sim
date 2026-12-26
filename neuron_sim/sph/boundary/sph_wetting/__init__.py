"""SPH wetting: contact-line geometry and per-wall Young forces between fluid particles and walls."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_wetting",
    summary="SPH contact-line geometry with uncompensated Young forces and per-wall reactions.",
    reference=("sph_wetting",),
    kernel=("build", "BINDING", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
