"""Polytropic gas loads on oriented FEM cavity boundaries."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_cavity_pressure",
    summary="Polytropic gas pressure loads on closed, oriented FEM cavity boundaries.",
    reference=("FemCavityPressure", "fem_cavity_pressure"),
    kernel=("build", "FemCavityPressure", "BINDING", "bind", "emit", "execute_ops", "CavityKernel", "run",
            "fem_cavity_pressure"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
