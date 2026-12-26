"""Two-endpoint implicit PD in world tangent coordinates."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_bimanual",
    summary="Two-endpoint implicit PD on common and relative tasks over a shared joint space.",
    reference=("BimanualResult", "step"),
    kernel=("build", "BINDING", "BimanualResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
