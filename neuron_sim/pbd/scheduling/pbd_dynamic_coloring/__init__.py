"""Rebuild writable-edge conflicts and project a distance network by color."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_dynamic_coloring",
    summary="Resident dynamic distance graph, stable greedy coloring and XPBD sweeps.",
    reference=("DynamicColoringStep", "pbd_dynamic_coloring"),
    kernel=("build", "BINDING", "Model", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
)
