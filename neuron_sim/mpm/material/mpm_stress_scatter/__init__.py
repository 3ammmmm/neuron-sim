"""Saint Venant–Kirchhoff response and node-owned spatial force reduction."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_stress_scatter",
    summary="Saint Venant-Kirchhoff response and node-owned spatial force reduction.",
    reference=("mpm_stress_scatter",),
    kernel=("build", "BINDING", "StressData", "ROLL_LIMIT", "node_sums", "node_forces", "emit", "execute_ops",
            "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
