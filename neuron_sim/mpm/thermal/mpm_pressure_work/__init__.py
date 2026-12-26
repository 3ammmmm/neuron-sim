"""Explicit pressure work and thermal pressure feedback for MPM particles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_pressure_work",
    summary="Explicit MPM pressure work with thermal pressure feedback and node-owned force reductions.",
    reference=("PressureWork", "mpm_pressure_work"),
    kernel=("build", "BINDING", "PressureWork", "emit", "execute_ops", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
