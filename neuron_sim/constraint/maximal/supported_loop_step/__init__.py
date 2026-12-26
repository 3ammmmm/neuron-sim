"""Resident and cyclic point joints share ordered device sweeps and independent loop state."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="supported_loop_step",
    summary="Resident and cyclic point joints share ordered device sweeps and independent loop state.",
    reference=("run",),
    kernel=("build", "build_resident", "emit"),
    static=("STAGES", "SEGMENT", "loop_model", "BINDING", "FIELDS", "ADVANCE", "LoopData", "attach", "layout",
            "make_data"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
