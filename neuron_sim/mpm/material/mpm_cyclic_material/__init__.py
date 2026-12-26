"""Directional cyclic MPM material with a reversal history and node-owned internal forces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_cyclic_material",
    summary="Directional Green strain fatigue with a reversal history and node-owned MPM internal forces.",
    reference=("CyclicHistory", "CyclicResult", "mpm_cyclic_material"),
    kernel=("build", "CyclicHistory", "CyclicResult", "HISTORY", "BINDING", "CyclicData", "Grid", "emit",
            "prepare", "result", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
