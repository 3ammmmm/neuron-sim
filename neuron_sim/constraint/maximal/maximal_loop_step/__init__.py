"""Runtime cycle selection and ordered point-joint recovery in one device launch."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="maximal_loop_step",
    summary="Runtime cycle selection and ordered point-joint recovery in one device launch.",
    reference=("run",),
    kernel=("build", "emit"),
    static=("STAGES", "LoopModel", "STATE", "INPUT", "HISTORY", "BINDING", "FIELDS", "LoopData", "layout",
            "make_data"),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
