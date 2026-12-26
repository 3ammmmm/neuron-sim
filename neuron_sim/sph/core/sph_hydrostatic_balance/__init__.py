"""Well-balanced SPH pressure and gravity step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_hydrostatic_balance",
    summary="Well-balanced SPH step that splits hydrostatic background pressure from its residual.",
    reference=("sph_hydrostatic_balance",),
    kernel=("build", "BINDING", "emit", "pack", "unpack", "sph_hydrostatic_balance"),
    static=(),
    host=(),
    device_entry="sph_hydrostatic_balance",
    status="simulator",
    internal=False,
)
