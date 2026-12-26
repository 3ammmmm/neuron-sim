"""Rigid geared rotors sharing independently loaded shafts."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_common_shaft",
    summary="Rigid geared rotor groups on shared shafts with implicit drag and runtime membership.",
    reference=("ShaftResult", "run"),
    kernel=("build", "ShaftResult", "BINDING", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
