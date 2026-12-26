"""Conservative SPH conduction followed by phase-dependent viscous drag."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_enthalpy_phase",
    summary="SPH enthalpy conduction with solid-liquid phase recovery and phase-dependent viscous drag.",
    reference=("sph_enthalpy_phase",),
    kernel=("build", "MATERIALS", "BINDING", "emit", "sph_enthalpy_phase"),
    static=(),
    host=(),
    device_entry="sph_enthalpy_phase",
    status="simulator",
    internal=False,
)
