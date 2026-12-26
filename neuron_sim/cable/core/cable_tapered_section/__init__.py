"""Section integrals and consistent nodal loads for tapered circular cable segments."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_tapered_section",
    summary="Mass, compliance, tension and consistent nodal loads of linearly tapered cable segments.",
    reference=("CableTaperedSection", "run"),
    kernel=("build", "CableTaperedSection", "BINDING", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
