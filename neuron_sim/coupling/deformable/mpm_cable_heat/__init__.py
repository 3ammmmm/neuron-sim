"""Conservative explicit heat exchange between MPM particles and cable arcs."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_cable_heat",
    summary="Single-step particle and cable heat exchange through a shared grid and arc samples.",
    reference=("CableHeat", "exchange"),
    kernel=("build", "BINDING", "HeatData", "Model", "prepare", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="prepare",
    reference_entry="exchange",
)
