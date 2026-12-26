"""Directional MPM drag in translating porous boxes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_porous_region",
    summary="Directional drag on MPM grid nodes inside moving oriented porous boxes, with reaction and dissipation.",
    reference=("mpm_porous_region",),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
