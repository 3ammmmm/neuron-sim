"""Rate-independent mixed-mode cohesive damage between sampled cloth edge frames."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_mixed_seam_damage",
    summary="Cohesive seam damage driven jointly by opening, slip and bending between two cloth edge frames.",
    reference=("MixedSeamDamage", "advance"),
    kernel=("build", "MixedSeamDamage", "emit", "advance"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="advance",
    reference_entry="advance",
    status="simulator",
    internal=False,
)
