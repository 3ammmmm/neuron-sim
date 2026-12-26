"""Solid-volume conserving porosity and implicit two-phase MPM drag."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_porosity_evolution",
    summary="Porosity and permeability evolution with implicit Darcy drag between solid and fluid MPM phases.",
    reference=("mpm_porosity_evolution",),
    kernel=("build", "BINDING", "emit", "execute_ops", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
